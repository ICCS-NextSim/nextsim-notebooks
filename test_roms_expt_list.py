import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import roms_expt_list


class ExperimentSelectionTests(unittest.TestCase):
    def test_selected_runs_resolve_to_experiment_names(self):
        runs, expts = roms_expt_list.roms_expt_list()
        names = [expts[run - 1] for run in runs]
        self.assertEqual(len(names), len(runs))
        self.assertTrue(all(isinstance(name, str) and name for name in names))

    def test_invalid_indices_report_valid_range(self):
        for runs in ([0], [-1], [3], [1.5], [True], []):
            with self.subTest(runs=runs), self.assertRaises(ValueError) as error:
                roms_expt_list.validate_runs(runs, ['first', 'second'])
            self.assertIn('roms_expt_list.py', str(error.exception))
            if runs:
                self.assertIn('between 1 and 2', str(error.exception))

    def test_repeated_runs_are_allowed(self):
        roms_expt_list.validate_runs([1, 1], ['first'])

    def test_plot_script_rejects_cached_module_from_other_directory(self):
        source = Path(__file__).with_name('valid_roms.py')
        tree = ast.parse(source.read_text(encoding='utf-8-sig'))
        statements = []
        for node in tree.body:
            if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ('expected_expt_file', 'loaded_expt_file')):
                statements.append(node)
            elif (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name)
                    and node.test.left.id == 'loaded_expt_file'):
                statements.append(node)
        self.assertEqual(len(statements), 3)
        code = compile(ast.Module(body=statements, type_ignores=[]), str(source), 'exec')
        namespace = {'__file__': str(source), 'os': os,
                     'roms_expt_list': SimpleNamespace(__file__=str(source.parent / 'other' /
                                                                     'roms_expt_list.py'))}
        with self.assertRaisesRegex(ImportError, 'Loaded experiment list from'):
            exec(code, namespace)


if __name__ == '__main__':
    unittest.main()
