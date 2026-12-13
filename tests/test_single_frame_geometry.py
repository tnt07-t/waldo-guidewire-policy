"""Synthetic checks for native coordinates and supported routes."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from guidewire.diagnostics.review_single_frame import (
    comparison_panel, connected_vessels, review_panel, vessel_map,
)
from guidewire.diagnostics.single_frame_geometry import _find_route, analyze_frame
from guidewire.diagnostics.temporal_wire import track_wire


class SingleFrameGeometryTests(unittest.TestCase):
    def test_retracting_tip_track_keeps_outward_tangent(self):
        masks = []
        for end in (103, 92, 78):
            mask = np.zeros((110, 150), dtype=bool)
            mask[56, 12:end + 1] = True
            masks.append(mask)
        for count in (2, 3):
            result = track_wire(tuple(masks[-count:]), tuple(masks[-count:]))
            np.testing.assert_array_equal(result.tips[:, 0], [103, 92, 78][-count:])
            np.testing.assert_allclose(result.tangent, [1, 0])
            self.assertEqual(result.support.max(), count - 1)

    def test_history_can_select_latest_wire_without_adding_old_pixels(self):
        older = np.zeros((100, 150), dtype=bool)
        older[40, 10:85] = True
        latest = older.copy()
        latest[40, 85:95] = True
        latest[70, 5:100] = True
        result = track_wire((older, latest), (older, latest))
        self.assertFalse(result.selected[-1][70].any())
        self.assertFalse((result.selected[-1] & ~latest).any())

        stationary = track_wire((older, older), (older, older))
        self.assertIsNone(stationary.tips)
        self.assertIsNone(stationary.tangent)

    def test_follow_bent_vessel_from_tip(self):
        frame = Image.new("L", (420, 360), 190)
        draw = ImageDraw.Draw(frame)
        draw.line([(0, 105), (108, 105)], fill=35, width=3)
        draw.line([(109, 105), (245, 105), (270, 164), (360, 164)],
                  fill=100, width=12, joint="curve")
        goal = (355.5, 164.5)
        result = analyze_frame(frame, goal)

        self.assertEqual(result.goal_xy, goal)
        self.assertEqual(result.cleaned.shape, (360, 420))
        self.assertLess(np.linalg.norm(np.array(result.tip_xy) - [108, 105]), 4)
        self.assertLess(result.angle_degrees, 10)
        self.assertLess(np.linalg.norm(result.route_xy[-1] - goal), 6)
        self.assertTrue(((result.route_xy[:, 0] > 238) & (result.route_xy[:, 1] < 115)).any())
        self.assertFalse(result.flags)
        self.assertEqual(review_panel(frame, result).width, 2 * frame.width)
        contrast = analyze_frame(frame, goal, vessels="contrast")
        self.assertEqual(comparison_panel(frame, result, contrast).width, 4 * frame.width)

    def test_vessel_map_bridges_short_gaps_to_seeded_vessels(self):
        for gap, bridged in ((12, True), (40, False)):
            with self.subTest(gap=gap):
                response = np.zeros((80, 200), dtype=np.float32)
                response[10:16, 5:80] = 0.15
                response[10:16, 30:40] = 0.9
                response[10:16, 80 + gap:190] = 0.15
                response[50:56, 5:190] = 0.3
                response[70:72, 5:15] = 0.9
                kept, _ = connected_vessels(response)
                self.assertTrue(kept[10:16, 5:80].all())
                self.assertEqual(kept[12, 80:80 + gap].all(), bridged)
                right = kept[10:16, 80 + gap:190]
                self.assertTrue(right.all() if bridged else not right.any())
                self.assertFalse(kept[50:56].any())
                self.assertFalse(kept[70:72].any())

                image = np.asarray(vessel_map(response))
                self.assertEqual(image.shape, (80, 200, 3))
                self.assertTrue((image == image[..., :1]).all())
                np.testing.assert_array_equal(image[52, 100], [19, 19, 19])
                self.assertGreater(image[12, 35, 0], image[12, 5, 0])
                if bridged:
                    np.testing.assert_array_equal(image[12, 85], image[12, 5])

    def test_darkness_guide_bridges_a_long_faint_gap(self):
        response = np.zeros((40, 260), dtype=np.float32)
        response[17:23, 5:90] = 0.15
        response[17:23, 40:50] = 0.9
        response[17:23, 150:250] = 0.15
        guide = np.zeros(response.shape, dtype=np.float32)
        guide[19:21, 90:150] = 1
        plain, _ = connected_vessels(response)
        guided, display = connected_vessels(response, guide)
        self.assertFalse(plain[17:23, 150:250].any())
        self.assertTrue(guided[17:23, 150:250].all())
        self.assertTrue(guided[20, 90:150].all())
        self.assertGreaterEqual(display[20, 120], 0.15)

    def test_disconnected_response_and_mask_do_not_create_routes(self):
        response = np.zeros((60, 90), dtype=np.float32)
        response[30:33, 9:81] = 0.8
        for block_signal in (True, False):
            with self.subTest(block_signal=block_signal):
                vessels = response.copy()
                ignore = np.zeros(vessels.shape, dtype=bool)
                if block_signal:
                    vessels[:, 39:51] = 0
                else:
                    ignore[:, 39:51] = True
                flags = []
                route, direction = _find_route(vessels, ignore, (10, 31), (79, 31), flags)

                self.assertEqual(len(route), 0)
                self.assertIsNone(direction)
                self.assertIn("No connected vessel response between tip and goal", flags)

    def test_uniform_frame_has_no_tip_or_angle(self):
        frame = Image.new("L", (140, 120), 150)
        result = analyze_frame(frame, (65.5, 65))

        self.assertIsNone(result.tip_xy)
        self.assertIsNone(result.angle_degrees)
        self.assertEqual(len(result.route_xy), 0)
        self.assertIn("No thin wire candidate", result.flags)


class LayerTests(unittest.TestCase):
    def stages(self):
        stages = []
        for end in (79, 89, 99):
            mask = np.zeros((150, 180), bool)
            mask[40, 10:end+1] = True
            mask[90, 10:110] = True
            faint = mask.copy()
            faint[40, end+1:end+15] = True
            stages.append(dict(thin=mask, faint=faint, clean=np.where(faint, .2, .8), response=mask.astype(float) + faint * .2))
        return stages

    def test_motion_breaks_close_ranking_and_recovers_extension(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        stages = self.stages()
        a = layered_wire(stages, recover=False)
        b = layered_wire(stages)
        np.testing.assert_array_equal(a.tips[-1], [99, 40])
        np.testing.assert_array_equal(b.tips[-1], [113, 40])
        self.assertEqual(b.recovered.sum(), 14)
        self.assertFalse((b.recovered & ~stages[-1]["faint"]).any())

    def test_stationary_border_and_sideways_rejection(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        stage = self.stages()[-1]
        stage["thin"][90] = False
        stage["faint"] = stage["thin"].copy()
        stage["faint"][40:65, 100] = True
        result = layered_wire([stage] * 3)
        np.testing.assert_array_equal(result.tips, [[99, 40]])
        self.assertIsNone(result.recovered)

    def test_uneven_moving_candidate_loses_despite_equal_median(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        stages = self.stages()
        for stage in stages:
            stage["clean"][40, 10:100:3] = .55
        track = layered_wire(stages)
        self.assertTrue(track.selected[-1][90, 20])
        self.assertFalse(track.selected[-1][40, 20])

    def test_coherent_motion_beats_longer_stationary_piece_but_jitter_does_not(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        stages = self.stages()
        for s in stages:
            s["thin"][90, 110:135] = True
            s["response"][90, 110:135] = 1.2
            s["clean"][90, 110:135] = .2
        self.assertTrue(layered_wire(stages).selected[-1][40, 20])
        jitter = [stages[2], stages[1], stages[2]]
        self.assertTrue(layered_wire(jitter).selected[-1][90, 20])

    def test_unstable_intensity_across_frames_disables_motion_preference(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        stages = self.stages()
        stages[0]["clean"][40] = .6
        self.assertTrue(layered_wire(stages).selected[-1][90, 20])

    def test_fragment_gray_or_width_mismatch_does_not_move_tip(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        for mismatch in ("gray", "width"):
            with self.subTest(mismatch=mismatch):
                stages = self.stages()
                s = stages[-1]
                if mismatch == "gray":
                    s["clean"][40, 100:114] = .55
                else:
                    s["faint"][39:42, 100:114] = True
                    s["clean"][39:42, 100:114] = .2
                    s["response"][39:42, 100:114] = .2
                result = layered_wire(stages)
                self.assertIsNone(result.recovered)
                self.assertIn("Fragment mismatch", result.status)
                np.testing.assert_array_equal(result.tips[-1], [99, 40])

    def test_width_variation_penalized(self):
        from guidewire.diagnostics.temporal_wire import _profile
        mask = np.zeros((25, 100), bool)
        mask[10:13, 10:90] = True
        gray = np.full(mask.shape, .25)
        even = _profile(mask, gray)
        mask[8:15, 40:70] = True
        self.assertGreater(_profile(mask, gray).variation, even.variation)

    def test_uniformity_rejects_sustained_changes_but_tolerates_single_pixel(self):
        from guidewire.diagnostics.temporal_wire import layered_wire
        stages = self.stages()
        for s in stages:
            s["thin"][90] = False
            s["clean"][40, 48] = .65
        self.assertTrue(layered_wire(stages).selected[-1].any())
        stages[-1]["clean"][40, 47:55] = .5
        track = layered_wire(stages)
        self.assertEqual(track.status, "No uniform candidate")
        self.assertFalse(track.selected[-1].any())
        self.assertIsNone(track.tips)

    def test_cleaned_overlay_and_masked_candidates(self):
        from guidewire.diagnostics.single_frame_geometry import wire_stage
        from guidewire.diagnostics.review_single_frame import _temporal_panel
        from guidewire.data.wire_localization import NATIVE_SIZE
        frame = Image.new("L", NATIVE_SIZE, 160)
        draw = ImageDraw.Draw(frame)
        artifacts = [(5, 300), (200, 1020), (820, 990), (962, 55),
                     (956, 224), (1038, 255), (600, 500)]
        for x, y in artifacts:
            draw.rectangle((x-3, y-3, x+3, y+3), fill=255 if x == 600 else 0)
        stage = wire_stage(frame)
        track = track_wire([stage["thin"]] * 3, [stage["response"]] * 3)
        panel = _temporal_panel([frame] * 3, (300, 330), [("Test", track)] * 3,
                                [stage["clean"]] * 3)
        for x, y in artifacts:
            self.assertFalse(stage["thin"][y, x] or stage["faint"][y, x])
            self.assertEqual(stage["response"][y, x], 0)
            self.assertEqual(panel.getpixel((x, y+32))[0], frame.getpixel((x, y)))
            self.assertAlmostEqual(panel.getpixel((x, y+frame.height+64))[0], 160, delta=1)
