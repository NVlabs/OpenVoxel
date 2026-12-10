# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

"""CPU-only release-boundary tests; no optional packages or downloads required."""
import ast
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def isolated_da3_function():
    """Execute the production loader without importing its CUDA dependencies."""
    tree = ast.parse((ROOT / 'src/utils/mono_utils.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_depthanythingv3')
    node.decorator_list = []
    module = ast.Module(body=[node], type_ignores=[])
    env = {'os': os, 'sys': sys, 'gather_todo_list': lambda *args, **kwargs: [0],
           'tqdm': types.SimpleNamespace(trange=lambda *args, **kwargs: range(*args)),
           'load_depth_to_camera': Mock(), 'torch': Mock()}
    exec(compile(ast.fix_missing_locations(module), '<isolated production DA3 loader>', 'exec'), env)
    return env['prepare_depthanythingv3'], env


class LocalMaterialsTests(unittest.TestCase):
    def test_demo_uses_release_model_pins_and_direct_answer_template(self):
        from types import SimpleNamespace

        class Qwen3TestModel:
            def eval(self):
                return self

        model_loader = Mock()
        model_loader.from_pretrained.return_value = Qwen3TestModel()
        processor_loader = Mock()
        template = processor_loader.from_pretrained.return_value.apply_chat_template
        template.side_effect = RuntimeError("captured template")
        transformers = SimpleNamespace(
            AutoModelForImageTextToText=model_loader, AutoProcessor=processor_loader,
            Qwen2_5_VLForConditionalGeneration=model_loader,
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, 'path', sys.path.copy()), patch.dict(
            sys.modules, {'gradio': Mock(), 'torch': Mock(), 'transformers': transformers}
        ):
            scene = Path(tmp) / 'test_scene'
            scene.mkdir()
            (scene / 'scene_map.json').write_text('{}')
            demo_module = runpy.run_path(str(ROOT / 'scripts/demo.py'))
            qwen35 = runpy.run_path(str(ROOT / 'scripts/qwen_models.py'))['QWEN35_REVISIONS']
            tested_models = {'Qwen/Qwen3-VL-8B-Instruct': '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', **qwen35}
            for name, revision in [*tested_models.items(), ('a/custom-model', None)]:
                with self.subTest(model=name):
                    if revision is None:
                        del transformers.AutoModelForImageTextToText
                        sys.modules.pop('qwen_models', None)
                    demo = demo_module['OpenVoxelDemo'](Path(tmp), name)
                    expected_pin = {'revision': revision} if revision else {}
                    model_loader.from_pretrained.assert_called_with(name, device_map='auto', dtype='auto', **expected_pin)
                    processor_loader.from_pretrained.assert_called_with(name, **expected_pin)
                    with self.assertRaisesRegex(RuntimeError, 'captured template'):
                        demo._generate([], {})
                    thinking = {'enable_thinking': False} if name in qwen35 else {}
                    template.assert_called_with([], tokenize=False, add_generation_prompt=True, **thinking)

    def test_caption_examples_are_complete(self):
        example_root = ROOT / 'assets/caption_refine_example'
        for i in range(1, 8):
            for filename in ('dam_caption.txt', 'refined_caption.txt'):
                path = example_root / f'obj_{i}' / filename
                with self.subTest(path=path):
                    self.assertTrue(path.read_text(encoding='utf-8').strip())

    def test_example_loader_reads_all_paired_captions(self):
        tree = ast.parse((ROOT / 'scripts/run_qwenvl_reason_caption_ref_ovs_modified.py').read_text())
        loop = next(n for n in tree.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'example_id')
        loader = compile(ast.Module(body=[loop], type_ignores=[]), '<example loader>', 'exec')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = {}
            for i in range(1, 8):
                directory = root / f'obj_{i}'
                directory.mkdir()
                rough = f'Synthetic rough caption {i}'
                refined = f'Synthetic refined caption {i}'
                (directory / 'dam_caption.txt').write_text(rough + '\n', encoding='utf-8')
                (directory / 'refined_caption.txt').write_text(refined + '\n', encoding='utf-8')
                for filename in ('topk_image.mp4', 'topk_mask.mp4', 'topk_masked_video.mp4'):
                    (directory / filename).write_bytes(b'stub clip')
                expected[directory.name] = {
                    'dam_caption': rough,
                    'refined_caption': refined,
                    'object_video_path': str(directory / 'topk_image.mp4'),
                    'object_masked_video_path': str(directory / 'topk_masked_video.mp4'),
                }

            env = {'os': os, 'EXAMPLE_ROOT': str(root), 'examples': {}}
            exec(loader, env)
            self.assertEqual(env['examples'], expected)
            env = {'os': os, 'EXAMPLE_ROOT': str(Path(tmp) / 'absent'), 'examples': {}}
            with self.assertRaises(FileNotFoundError):
                exec(loader, env)

    def test_da3_missing_model_fails_before_optional_import(self):
        loader, _ = isolated_da3_function()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, 'will not download'):
                loader([], tmp, model_path='')

    def test_da3_incomplete_model_rejected(self):
        loader, _ = isolated_da3_function()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'config.json').write_text('{}')
            with self.assertRaises(FileNotFoundError):
                loader([], tmp, model_path=tmp)

    def test_da3_passes_local_path_and_offline_flag(self):
        loader, _ = isolated_da3_function()
        fake_api = types.ModuleType('depth_anything_3.api')
        fake_api.DepthAnything3 = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('config.json', 'model.safetensors'):
                (Path(tmp) / name).write_text('test fixture; not real model bytes')
            with patch.dict(sys.modules, {'depth_anything_3.api': fake_api}):
                loader([], tmp, model_path=tmp)
            fake_api.DepthAnything3.from_pretrained.assert_called_once_with(os.path.abspath(tmp), local_files_only=True)

    def test_cached_da3_does_not_load_optional_package(self):
        loader, env = isolated_da3_function()
        env['gather_todo_list'] = lambda *args, **kwargs: []
        with tempfile.TemporaryDirectory() as tmp:
            loader([], tmp)
        env['load_depth_to_camera'].assert_called_once()

    def test_dataset_script_requires_local_archive(self):
        result = subprocess.run(['bash', str(ROOT / 'scripts/prepare_data.sh')], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not download data', result.stderr)
        source = (ROOT / 'scripts/prepare_data.sh').read_text()
        for command in ('hf download', 'huggingface-cli download', 'wget ', 'curl '):
            self.assertNotIn(command, source)
        self.assertFalse((ROOT / 'scripts/download_data.sh').exists())


if __name__ == '__main__':
    unittest.main()
