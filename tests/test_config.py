import json
from pathlib import Path
import sys
import tempfile
import unittest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from resolve_config import resolve

class ConfigTests(unittest.TestCase):
    def load(self,data,node=None):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cluster.yaml"
            p.write_text(yaml.safe_dump(data) if isinstance(data,dict) else data)
            return resolve(p,node)

    def test_precedence(self):
        r=self.load({"driver_version":"A"},{"driver_version":"B","gpu_architecture":"9.0"})
        self.assertEqual(r["config"]["driver_version"],"A")
        self.assertEqual(r["sources"]["driver_version"],"user_provided")
        self.assertEqual(r["sources"]["gpu_architecture"],"auto_detected")
        self.assertEqual(r["sources"]["strict_mode"],"recommended_default")
        self.assertEqual(r["sources"]["num_nodes"],"unknown")
        self.assertIn("driver_version",[v["field"] for v in r["conflicts"]])
        self.assertIn("base_image_digest",r["required_inputs"])

    def test_reject_schema_credentials_duplicates(self):
        for bad in ({"training_args":"a; b"},{"build_args":{"ACCESS_TOKEN":"fixture-value"}},{"training_args":["--password=fixture-value"]},{"master_port":70000},"scheduler: ssh\nscheduler: local\n"):
            with self.subTest(bad=type(bad).__name__),self.assertRaises(ValueError):self.load(bad)

    def test_placeholder_and_layout(self):
        r=self.load({"project_name":"${PROJECT}","scheduler":"local","num_nodes":2})
        self.assertIn("project_name",r["required_inputs"])
        self.assertTrue(r["conflicts"])
        for path in (ROOT/"examples").glob("*/cluster.yaml"):
            example=resolve(path)
            self.assertFalse(example["conflicts"],path)
            self.assertIn("training_image_digest",example["required_inputs"])

    def test_network_conflict(self):
        self.assertTrue(self.load({"network_backend":"tcp","rdma_devices":["mlx5_1"]})["conflicts"])
        self.assertTrue(self.load({"rdma_devices":["ib0"],"rdma_ports":[1,2]})["conflicts"])
        self.assertFalse(self.load({"network_backend":"tcp"})["conflicts"])

