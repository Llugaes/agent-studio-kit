"""Verify the installation without putting the checkout on sys.path."""

import json
import unittest
from importlib import metadata, resources

import agent_runtime
from agent_runtime import Definition, Project
from agent_runtime.graph import Graph


class Distribution(unittest.TestCase):
    def test_public_package(self):
        self.assertEqual(metadata.version("leap-agent-studio-runtime"), agent_runtime.__version__)
        self.assertEqual(Project("empty").catalog(), {})

    def test_resources(self):
        root = resources.files(agent_runtime)
        for name, model in (("agent", Definition), ("graph", Graph)):
            contents = root.joinpath(f"{name}.schema.json").read_text(encoding="utf-8")
            self.assertEqual(json.loads(contents), model.model_json_schema())
        self.assertTrue(root.joinpath("designer.md").read_text(encoding="utf-8").strip())
        prompts = json.loads(root.joinpath("workflow_prompts.json").read_text(encoding="utf-8"))
        self.assertIn("agent", prompts)
