import ast
import unittest
from pathlib import Path


class HoopObservationsPersistenceTests(unittest.TestCase):

    def test_video_pipeline_saves_hoop_evidence(self):
        source = Path(
            "app/api/video.py"
        ).read_text(encoding="utf-8")

        tree = ast.parse(source)

        functions = [
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "run_full_analysis"
        ]

        self.assertEqual(len(functions), 1)

        function_source = ast.get_source_segment(
            source, functions[0]
        )

        self.assertIn(
            '"hoop_observations.json"',
            function_source,
        )
        self.assertIn(
            '"rim_frames": rim_frames',
            function_source,
        )
        self.assertIn(
            '"scene_cuts": scene_cuts',
            function_source,
        )
        self.assertIn(
            '"position_type": "scene_aware_smoothed_or_reused"',
            function_source,
        )


if __name__ == "__main__":
    unittest.main()
