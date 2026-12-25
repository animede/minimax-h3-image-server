"""text_encoder を置く GPU の決め方(GPU は使わない。torch.cuda の値を差し替える)。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from app import engine as E


def make(te_device="", device="cuda:0", reserve=1.0):
    return E.Engine(SimpleNamespace(device=device, te_device=te_device, vram_reserve_gb=reserve, vram_gb="auto", vram_fallback=True))


class PickTeDeviceTests(unittest.TestCase):
    def gpus(self, *sizes):
        """sizes = [(総容量 GB, 空き GB), ...]。空きを聞かれた GPU を self.asked に残す。"""
        self.asked = []

        def free(d):
            self.asked.append(torch.device(d).index)
            total, avail = sizes[torch.device(d).index]
            return int(avail * 2**30), int(total * 2**30)
        for name, new in (("device_count", lambda: len(sizes)), ("mem_get_info", free),
                          ("get_device_properties", lambda d: SimpleNamespace(total_memory=int(sizes[torch.device(d).index][0] * 2**30)))):
            p = patch.object(torch.cuda, name, new)
            p.start()
            self.addCleanup(p.stop)

    def pick(self, **kw):
        return str(make(**kw)._pick_te_device())

    def test_two_16gb_gpus_stay_on_the_first(self):
        self.gpus((15.54, 14.8), (15.54, 15.3))
        self.assertEqual(self.pick(), "cuda:0")
        self.assertEqual(self.asked, [])               # 使わない 2 枚目に CUDA コンテキストを作らない

    def test_second_gpu_with_room_is_used(self):
        self.gpus((15.54, 14.8), (23.6, 23.0))
        self.assertEqual(self.pick(), "cuda:1")

    def test_busy_second_gpu_is_not_used(self):
        self.gpus((23.6, 23.0), (47.3, 10.0))
        self.assertEqual(self.pick(), "cuda:0")

    def test_reserve_counts(self):
        self.gpus((23.6, 23.0), (23.6, 19.0))
        self.assertEqual(self.pick(), "cuda:1")
        self.assertEqual(self.pick(reserve=2.0), "cuda:0")

    def test_one_gpu(self):
        self.gpus((23.6, 23.0))
        self.assertEqual(self.pick(), "cuda:0")

    def test_explicit_choice_wins(self):
        self.gpus((15.54, 14.8), (15.54, 15.3))
        self.assertEqual(self.pick(te_device="cuda:1"), "cuda:1")

    def test_status_before_load(self):
        self.gpus((15.54, 14.8), (15.54, 15.3))
        with patch.object(torch.cuda, "memory_allocated", lambda d: 0), patch.object(E.pruned_image, "pinned_gb", lambda: {}):
            for te, want in (("", None), ("cuda:1", "cuda:1")):
                e = make(te_device=te)
                e.s.transformer_quant = "auto"
                self.assertEqual(e.status()["te_device"], want)


class TeOomFallbackTests(unittest.TestCase):
    """2 枚目に置いた TE の側で OOM したら、構成を下げ続けるのではなく TE を 1 枚目に戻す。"""

    def run_generate(self, oom_on, **kw):
        e = make(**kw)
        e.s.default_steps, e.s.default_generation_area, e.s.max_pixels = 3, "requested", 4096 * 4096
        e.s.transformer_quant = e.s.te_stream = e.s.transformer_stream = e.s.te_host = e.s.transformer_host = "auto"
        ooms, self.tried = {0: 0, 1: 0}, []

        def attempt(*a):
            if e.profile is None:
                e.profile = e._resolve_profile()
            self.tried.append((str(e.te_device), e.profile.name))
            if len(self.tried) == 1:
                ooms[oom_on] += 1
                raise torch.cuda.OutOfMemoryError("x")
            return "ok"

        def unload():
            e.profile = None
        gb = 2**30
        with patch.object(e, "_generate_locked", attempt), patch.object(e, "_unload_locked", unload), patch.object(e, "_cap_allocator"), \
                patch.object(torch.cuda, "device_count", lambda: 2), patch.object(torch.cuda, "empty_cache"), \
                patch.object(torch.cuda, "mem_get_info", lambda d: (int(23 * gb), int(23.6 * gb))), \
                patch.object(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=int(23.6 * gb))), \
                patch.object(torch.cuda, "memory_stats", lambda d: {"num_ooms": ooms[torch.device(d).index]}):
            e.profile = e._resolve_profile()         # 2 回目以降の生成(ロード済み)
            req = SimpleNamespace(steps=3, generation_area=None, width=1024, height=1024)
            self.assertEqual(e.generate(req, [], None, None), "ok")

    def test_te_side_moves_the_te(self):
        self.run_generate(oom_on=1)
        self.assertEqual(self.tried, [("cuda:1", "48gb"), ("cuda:0", "16gb")])

    def test_transformer_side_lowers_the_profile(self):
        self.run_generate(oom_on=0)
        self.assertEqual(self.tried, [("cuda:1", "48gb"), ("cuda:1", "32gb")])

    def test_explicit_te_gpu_is_not_moved(self):
        self.run_generate(oom_on=1, te_device="cuda:1")
        self.assertEqual(self.tried, [("cuda:1", "48gb"), ("cuda:1", "32gb")])


if __name__ == "__main__":
    unittest.main()
