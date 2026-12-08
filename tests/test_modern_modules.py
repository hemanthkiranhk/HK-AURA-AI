
import unittest

from query_planner import plan_query
from search_fusion import fuse_candidate, rank_candidates


class QueryPlannerTests(unittest.TestCase):

    def test_combined_query(self):

        plan = plan_query(
            "person in red shirt wearing glasses and walking"
        )

        self.assertIn(
            "red",
            plan["requested_colors"]
        )

        self.assertIn(
            "walking",
            plan["requested_activities"]
        )

        self.assertIn(
            "person",
            plan["requested_objects"]
        )

        self.assertIn(
            "glasses",
            plan["requested_objects"]
        )

    def test_empty_query_rejected(self):

        with self.assertRaises(ValueError):
            plan_query(" ")


class SearchFusionTests(unittest.TestCase):

    def test_partial_evidence_not_verified(self):

        result = fuse_candidate({
            "similarity": 0.4,
            "required_conditions": ["red", "walking"],
            "confirmed_conditions": ["red"],
        })

        self.assertEqual(
            result["verification_status"],
            "partial_evidence"
        )

    def test_ranking(self):

        results = rank_candidates([
            {"similarity": 0.1},
            {"similarity": 0.8},
        ])

        self.assertGreaterEqual(
            results[0]["fused_score"],
            results[1]["fused_score"]
        )


if __name__ == "__main__":
    unittest.main()
