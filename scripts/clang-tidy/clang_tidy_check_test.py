#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for the pure helpers of clang_tidy_check.py.

Run: python3 scripts/clang-tidy/clang_tidy_check_test.py

Covers changed-file discovery (cwd independence), -U0 added-line hunk
parsing, warning parsing (file/line/check) and compile database loading.
Shallow-clone healing: a CI-style --depth=1 checkout of a merge ref must
deepen itself until the merge base is reachable, and diff failures must
surface as None (blocking in main) instead of empty results. main() fail
paths (unreachable merge base, failed diff, unresolvable base ref in CI)
block with exit 1.
Requires git on PATH; all scenarios run inside throwaway repositories.
"""
from contextlib import contextmanager
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import clang_tidy_check as ctc


def _git(args, cwd):
    return subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)


class GitRepoTestCase(unittest.TestCase):
    """Base class providing a throwaway git repo with one committed file."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="clang_tidy_check_test_")
        os.makedirs(os.path.join(self.tmp, "src"))
        self._write("src/foo.cc", "int a;\nint b;\nint c;\nint d;\nint e;\n")
        _git(["init", "-q"], self.tmp)
        # pin the default branch name: ensure_merge_base's deepen refspec
        # targets refs/heads/master and must not depend on init.defaultBranch
        _git(["symbolic-ref", "HEAD", "refs/heads/master"], self.tmp)
        _git(["config", "user.email", "ut@example.com"], self.tmp)
        _git(["config", "user.name", "ut"], self.tmp)
        _git(["add", "."], self.tmp)
        _git(["commit", "-q", "-m", "base"], self.tmp)
        self.base_ref = _git(["rev-parse", "HEAD"], self.tmp).stdout.strip()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, rel, content):
        path = os.path.join(self.tmp, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fp:
            fp.write(content)

    def _commit(self, rel):
        _git(["add", rel], self.tmp)
        _git(["commit", "-q", "-m", "change"], self.tmp)


class TestGetAddedLineRanges(GitRepoTestCase):
    def test_inserted_lines(self):
        self._write("src/foo.cc", "int a;\nint added1;\nint added2;\nint b;\nint c;\nint d;\nint e;\n")
        self._commit("src/foo.cc")
        added = ctc.get_added_line_ranges(self.base_ref, "src/foo.cc", self.tmp)
        self.assertEqual(added, {2, 3})

    def test_lines_added_at_top(self):
        self._write("src/foo.cc", "int z1;\nint z2;\nint a;\nint b;\nint c;\nint d;\nint e;\n")
        self._commit("src/foo.cc")
        added = ctc.get_added_line_ranges(self.base_ref, "src/foo.cc", self.tmp)
        self.assertEqual(added, {1, 2})

    def test_no_added_lines_on_pure_deletion(self):
        self._write("src/foo.cc", "int a;\nint b;\nint c;\nint e;\n")
        self._commit("src/foo.cc")
        added = ctc.get_added_line_ranges(self.base_ref, "src/foo.cc", self.tmp)
        self.assertEqual(added, set())

    def test_diff_failure_returns_none_not_empty(self):
        # a failed diff must never be mistaken for "no added lines"
        self._write("src/foo.cc", "int a;\nint added;\n")
        self._commit("src/foo.cc")
        broken = subprocess.CompletedProcess(args=[], returncode=128, stdout="", stderr="fatal: no merge base")
        with unittest.mock.patch.object(ctc, "run", return_value=broken):
            self.assertIsNone(ctc.get_added_line_ranges(self.base_ref, "src/foo.cc", self.tmp))


class TestGetChangedFiles(GitRepoTestCase):
    def test_cpp_only_and_cwd_independent(self):
        self._write("src/bar.cc", "int f;\n")
        self._write("doc/readme.md", "text\n")
        self._commit("src/bar.cc")
        self._commit("doc/readme.md")
        sub = os.path.join(self.tmp, "build")
        os.makedirs(sub)
        old = os.getcwd()
        os.chdir(sub)  # simulate build.sh invoking the check from the build dir
        try:
            files = ctc.get_changed_files(self.base_ref, self.tmp)
        finally:
            os.chdir(old)
        self.assertEqual(files, ["src/bar.cc"])

    def test_renamed_and_modified_file_included(self):
        # rename + modify: --diff-filter=ACMR must still list the new path
        _git(["mv", "src/foo.cc", "src/renamed.cc"], self.tmp)
        self._write("src/renamed.cc", "int a;\nint b;\nint c;\nint d;\nint e;\nint newline;\n")
        self._commit("src/renamed.cc")
        files = ctc.get_changed_files(self.base_ref, self.tmp)
        self.assertEqual(files, ["src/renamed.cc"])

    def test_diff_failure_returns_none_not_empty(self):
        # a failed diff must never be mistaken for "no changed files" (the
        # shallow-clone silent-skip regression)
        self._write("src/bar.cc", "int f;\n")
        self._commit("src/bar.cc")
        broken = subprocess.CompletedProcess(args=[], returncode=128, stdout="", stderr="fatal: no merge base")
        with unittest.mock.patch.object(ctc, "run", return_value=broken):
            self.assertIsNone(ctc.get_changed_files(self.base_ref, self.tmp))

    def test_non_ascii_path_is_not_quoted_away(self):
        # with core.quotepath=true (git default) the name-only diff emits
        # quoted/escaped paths that never match a real file: the change would
        # silently vanish from the interception
        self._write("src/算子.cc", "int a;\nint b;\n")
        _git(["add", "src/算子.cc"], self.tmp)
        _git(["commit", "-q", "-m", "cjk path"], self.tmp)
        files = ctc.get_changed_files(self.base_ref, self.tmp)
        self.assertEqual(files, ["src/算子.cc"])


class TestShallowHealing(GitRepoTestCase):
    """CI checkouts are --depth=1 fetches of the PR merge ref: the merge base
    is unreachable until the history is deepened."""

    def _fork_with_shallow_canonical(self, shallow_head=True, synced_fork=False):
        server = Path(self.tmp) / "servers"
        server.mkdir()
        fork = server / "fork.git"
        canonical = server / "canonical.git"
        _git(["clone", "--quiet", "--bare", self.tmp, str(fork)], self.tmp)
        self._write("src/upstream.cc", "int upstream;\n")
        self._commit("src/upstream.cc")
        _git(["clone", "--quiet", "--bare", self.tmp, str(canonical)], self.tmp)
        if synced_fork:
            self.assertEqual(_git(["push", "--quiet", str(fork), "master"], self.tmp).returncode, 0)
        _git(["checkout", "-q", "-b", "feature", self.base_ref], self.tmp)
        self._write("src/private.cc", "int private_change;\n")
        self._commit("src/private.cc")
        _git(["push", "--quiet", str(fork), "feature"], self.tmp)
        checkout = Path(self.tmp) / "checkout"
        depth = ["--depth=1"] if shallow_head else []
        self.assertEqual(_git(["clone", "--quiet", *depth, "--branch=feature", fork.as_uri(), str(checkout)],
                              self.tmp).returncode, 0)
        self.assertEqual(_git(["fetch", "--quiet", "--depth=1", canonical.as_uri(),
                               "+refs/heads/master:refs/remotes/gitcode-upstream/master"], checkout).returncode, 0)
        _git(["config", "url." + canonical.as_uri() + ".insteadOf", "https://gitcode.com/cann/hcomm.git"], checkout)
        return str(checkout), canonical

    def test_shallow_fork_deepens_without_fetching_full_history(self):
        checkout, _ = self._fork_with_shallow_canonical(synced_fork=True)
        self.assertNotEqual(_git(["merge-base", "gitcode-upstream/master", "HEAD"], checkout).returncode, 0)
        fetches = []
        real_run = ctc.run

        def trace_fetches(cmd, cwd=None, timeout=None):
            if cmd[:2] == ["git", "fetch"]:
                fetches.append(cmd)
            return real_run(cmd, cwd=cwd, timeout=timeout)

        # Keep Git object traversal and transport real; URL identity has its
        # own real-remote tests and is isolated from this history fixture.
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}), \
             unittest.mock.patch.object(ctc, "detect_repo_basename", return_value="hcomm"), \
             unittest.mock.patch.object(ctc, "run", side_effect=trace_fetches):
            self.assertEqual(ctc.ensure_merge_base("gitcode-upstream/master", checkout), self.base_ref)
        self.assertEqual([cmd[4:] for cmd in fetches],
                         [["--deepen=1", "origin", "+refs/heads/master:refs/remotes/origin/master"]])
        self.assertEqual(ctc.get_changed_files("gitcode-upstream/master", checkout), ["src/private.cc"])

    def test_unsynced_fork_falls_back_to_canonical_after_deepening(self):
        checkout, _ = self._fork_with_shallow_canonical(shallow_head=False)
        self.assertNotEqual(_git(["merge-base", "gitcode-upstream/master", "HEAD"], checkout).returncode, 0)
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}), \
             unittest.mock.patch.object(ctc, "detect_repo_basename", return_value="hcomm"), \
             unittest.mock.patch.object(ctc, "run", wraps=ctc.run) as git_run:
            self.assertEqual(ctc.ensure_merge_base("gitcode-upstream/master", checkout), self.base_ref)
        fetches = [call[0][0][4:] for call in git_run.call_args_list if call[0][0][:2] == ["git", "fetch"]]
        refspec = "+refs/heads/master:refs/remotes/origin/master"
        self.assertEqual(fetches, [
            ["--deepen=1", "origin", refspec],
            ["--deepen=10", "origin", refspec],
            ["--deepen=100", "origin", refspec],
            ["--unshallow", "https://gitcode.com/cann/hcomm.git"],
        ])

    def test_canonical_shallow_ref_recovers_without_configured_remote(self):
        checkout, _ = self._fork_with_shallow_canonical(shallow_head=False)
        self.assertEqual(_git(["remote", "remove", "origin"], checkout).returncode, 0)
        self.assertEqual(_git(["remote", "add", "canonical-source", "git@gitcode.com:cann/hcomm.git"],
                              checkout).returncode, 0)
        self.assertEqual(_git(["config", "branch.feature.remote", "canonical-source"], checkout).returncode, 0)
        self.assertNotEqual(_git(["merge-base", "gitcode-upstream/master", "HEAD"], checkout).returncode, 0)
        with unittest.mock.patch.object(ctc, "run", wraps=ctc.run) as git_run:
            self.assertEqual(ctc.ensure_merge_base("gitcode-upstream/master", checkout), self.base_ref)
        fetches = [call[0][0][4:] for call in git_run.call_args_list if call[0][0][:2] == ["git", "fetch"]]
        self.assertEqual(fetches, [["--unshallow", "https://gitcode.com/cann/hcomm.git"]])

    def test_unavailable_shallow_canonical_cache_warns_without_success(self):
        checkout, canonical = self._fork_with_shallow_canonical()
        self.assertEqual(_git(["remote", "remove", "origin"], checkout).returncode, 0)
        _git(["config", "--unset", "url." + canonical.as_uri() + ".insteadOf"], checkout)
        missing = (Path(self.tmp) / "missing.git").as_uri()
        _git(["config", "url." + missing + ".insteadOf", "https://gitcode.com/cann/hcomm.git"], checkout)
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}), \
             unittest.mock.patch.object(ctc, "detect_repo_basename", return_value="hcomm"):
            with self.assertLogs(ctc.log, level="WARNING") as logs:
                self.assertEqual(ctc.ensure_merge_base("refs/remotes/gitcode-upstream/master", checkout), "")
        self.assertIn("canonical unshallow failed", " ".join(logs.output))

    def test_ambiguous_shallow_canonical_cache_does_not_fetch(self):
        checkout, canonical = self._fork_with_shallow_canonical()
        self.assertEqual(_git(["config", "--unset", "url." + canonical.as_uri() + ".insteadOf"],
                              checkout).returncode, 0)
        self.assertEqual(_git(["remote", "rename", "origin", "fork"], checkout).returncode, 0)
        self.assertEqual(_git(["remote", "add", "hccl", "https://gitcode.com/cann/hccl.git"],
                              checkout).returncode, 0)
        self.assertNotEqual(_git(["merge-base", "gitcode-upstream/master", "HEAD"], checkout).returncode, 0)
        # Exercise real identity detection and local Git transports. A regression
        # must fail without contacting an external canonical repository.
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master", "GIT_ALLOW_PROTOCOL": "file"}):
            with self.assertLogs(ctc.log, level="WARNING") as logs:
                self.assertEqual(ctc.ensure_merge_base("gitcode-upstream/master", checkout), "")
        self.assertIn("ambiguous GitCode repository identity", " ".join(logs.output))
        self.assertNotIn("canonical unshallow", " ".join(logs.output))

    def _make_merge_ref(self):
        """Create a merge commit (base + PR head) like the CI merge ref and return its sha."""
        _git(["checkout", "-q", "-b", "pr"], self.tmp)
        self._write("src/foo.cc", "int a;\nint prline;\nint b;\nint c;\nint d;\nint e;\n")
        self._commit("src/foo.cc")
        pr_head = _git(["rev-parse", "HEAD"], self.tmp).stdout.strip()
        tree = _git(["rev-parse", pr_head + "^{tree}"], self.tmp).stdout.strip()
        m = _git(["commit-tree", "-p", self.base_ref, "-p", pr_head, "-m", "merge ref", tree], self.tmp)
        merge_sha = m.stdout.strip()
        # the CI fetches the merge ref by sha; a local file:// transport only
        # advertises refs, so publish the same commit on a branch for the test
        _git(["branch", "merge-ref", merge_sha], self.tmp)
        _git(["checkout", "-q", "--detach", self.base_ref], self.tmp)
        return merge_sha

    def _shallow_checkout(self, sha):
        """Replicate the CI checkout: init + remote + --depth=1 fetch of the merge ref."""
        dst = tempfile.mkdtemp(prefix="clang_tidy_shallow_")
        self.addCleanup(shutil.rmtree, dst, ignore_errors=True)
        _git(["init", "-q"], dst)
        _git(["remote", "add", "origin", Path(self.tmp).as_uri()], dst)
        _git(["fetch", "--depth=1", "origin", "merge-ref"], dst)
        _git(["checkout", "--force", sha], dst)
        return dst

    def test_ensure_merge_base_heals_shallow_checkout(self):
        merge_sha = self._make_merge_ref()
        dst = self._shallow_checkout(merge_sha)
        self.assertTrue(ctc.is_shallow_repo(dst))
        # the pre-fix failure mode: three-dot diff has no merge base
        self.assertNotEqual(_git(["diff", self.base_ref + "...HEAD"], dst).returncode, 0)
        # pin TARGET_BRANCH so a host-level export cannot skew the refspec
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}):
            mb = ctc.ensure_merge_base(self.base_ref, dst)
        self.assertTrue(mb)  # healed: deepened until the merge base is reachable
        self.assertEqual(_git(["diff", "--name-only", "--diff-filter=ACMR", self.base_ref + "...HEAD", "--", "*.cc"], dst).returncode, 0)
        files = ctc.get_changed_files(self.base_ref, dst)
        self.assertEqual(files, ["src/foo.cc"])

    def test_ensure_merge_base_unshallow_recovers_unadvertised_merge_ref(self):
        # "F1" shape: the server keeps only master (pr + merge-ref branches
        # deleted). The deepen ladder cannot deliver the pr-side parent; the
        # restricted (refspec-carrying) unshallow must still recover it.
        merge_sha = self._make_merge_ref()
        dst = self._shallow_checkout(merge_sha)
        # pre-fetch master like resolve_base_ref does in CI (the probe below
        # still fails: the shallow boundary hides HEAD's parents)
        _git(["fetch", "--quiet", "--no-tags", "origin", "+refs/heads/master:refs/remotes/origin/master"], dst)
        _git(["branch", "-D", "pr", "merge-ref"], self.tmp)
        # trace the git fetches so the test proves WHICH healing path ran:
        # the ladder must fail (3 deepen fetches, probe still failing) and
        # the unshallow must be the one that recovers
        fetch_calls = []
        real_run = ctc.run
        probe_failures = {"count": 0}

        def traced_run(cmd, cwd=None, timeout=None):
            if cmd[1] == "fetch":
                fetch_calls.append(" ".join(cmd))
            r = real_run(cmd, cwd=cwd, timeout=timeout)
            if cmd[1] == "merge-base" and r.returncode != 0:
                probe_failures["count"] += 1
            return r

        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}), \
             unittest.mock.patch.object(ctc, "run", side_effect=traced_run):
            mb = ctc.ensure_merge_base(self.base_ref, dst)
        self.assertTrue(mb)
        # the ladder genuinely ran and failed before the unshallow recovered
        self.assertEqual(len([c for c in fetch_calls if "--deepen=" in c]), 3)
        self.assertTrue(any("--unshallow" in c for c in fetch_calls))
        self.assertGreater(probe_failures["count"], 0)
        files = ctc.get_changed_files(self.base_ref, dst)
        self.assertEqual(files, ["src/foo.cc"])

    def test_deepen_fetch_failure_falls_back_to_refspecless_unshallow(self):
        # a failing deepen fetch ("couldn't find remote ref": the derived
        # target branch does not exist) must NOT be read as an unreachable
        # remote: the refspec-less unshallow expands from the shallow boundary
        # and heals anyway - otherwise a wrong branch name would hard-block
        # every PR in CI
        calls = []

        def fake_run(cmd, cwd=None, timeout=None):
            calls.append(list(cmd))
            if cmd[1] == "merge-base":
                unshallowed = any("--unshallow" in " ".join(c) for c in calls[:-1])
                rc, out = (0, "abc123\n") if unshallowed else (1, "")
                return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr="")
            if cmd[1] == "rev-parse" and "--is-shallow-repository" in cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="true\n", stderr="")
            if cmd[1] == "remote":
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="https://example.com/x.git\n", stderr="")
            if cmd[1] == "fetch" and "--deepen=" in " ".join(cmd):
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="",
                                                    stderr="fatal: couldn't find remote ref refs/heads/master")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with unittest.mock.patch.object(ctc, "run", side_effect=fake_run):
            self.assertEqual(ctc.ensure_merge_base("origin/master", self.tmp), "abc123")
        unshallow_calls = [" ".join(c) for c in calls if "--unshallow" in " ".join(c)]
        self.assertEqual(len(unshallow_calls), 1)
        # the fallback unshallow must be refspec-less: a dangling refspec
        # would make it fail the same way the deepen fetches did
        self.assertNotIn("refs/heads/", unshallow_calls[0])

    def test_deepen_and_unshallow_both_failing_returns_empty(self):
        # both heal fetches failing (truly unreachable remote): no sha
        calls = []

        def fake_run(cmd, cwd=None, timeout=None):
            calls.append(list(cmd))
            if cmd[1] == "merge-base":
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="")
            if cmd[1] == "rev-parse" and "--is-shallow-repository" in cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="true\n", stderr="")
            if cmd[1] == "remote":
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="https://example.com/x.git\n", stderr="")
            if cmd[1] == "fetch":
                return subprocess.CompletedProcess(args=[], returncode=1, stdout="",
                                                    stderr="fatal: unable to access: connection refused")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with unittest.mock.patch.object(ctc, "run", side_effect=fake_run):
            self.assertEqual(ctc.ensure_merge_base("origin/master", self.tmp), "")
        self.assertTrue(any("--unshallow" in " ".join(c) for c in calls))

    def test_ensure_merge_base_ok_in_full_repo(self):
        self._write("src/foo.cc", "int a;\nint added;\n")
        self._commit("src/foo.cc")
        mb = ctc.ensure_merge_base(self.base_ref, self.tmp)
        self.assertEqual(mb, self.base_ref)

    def test_ensure_merge_base_unreachable_remote_returns_empty(self):
        merge_sha = self._make_merge_ref()
        dst = self._shallow_checkout(merge_sha)
        _git(["remote", "set-url", "origin", "file:///nonexistent/repo"], dst)
        self.assertEqual(ctc.ensure_merge_base(self.base_ref, dst), "")


class TestTargetBranchOf(unittest.TestCase):
    """_target_branch_of must strip only real prefixes, never the branch's
    own directory segments (release/v1.0 stays release/v1.0)."""

    def _tb(self, base_ref, remote, target_branch):
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": target_branch}):
            return ctc._target_branch_of(base_ref, remote)

    def test_plain_branch_name_with_slash_kept(self):
        self.assertEqual(self._tb("origin/master", "origin", "release/v1.0"), "release/v1.0")

    def test_remote_qualified_value_stripped(self):
        self.assertEqual(self._tb("origin/master", "origin", "origin/release/v1.0"), "release/v1.0")

    def test_refs_heads_prefix_stripped(self):
        self.assertEqual(self._tb("origin/master", "origin", "refs/heads/master"), "master")

    def test_base_ref_remote_qualified_derivation_keeps_slashes(self):
        self.assertEqual(self._tb("upstream/release/v1.0", "upstream", ""), "release/v1.0")

    def test_base_ref_gitcode_upstream_fallback_derivation(self):
        # resolve_base_ref's canonical-URL fallback returns
        # gitcode-upstream/<tb>; the branch name must still be derived
        self.assertEqual(self._tb("gitcode-upstream/master", "origin", ""), "master")
        self.assertEqual(self._tb("gitcode-upstream/release/v1.0", "origin", ""), "release/v1.0")

    def test_base_ref_local_branch_used_verbatim(self):
        self.assertEqual(self._tb("feature/x", "origin", ""), "feature/x")

    def test_bare_sha_falls_back_to_master(self):
        self.assertEqual(self._tb("0123abcd", "origin", ""), "master")


class TestMainFailClosed(GitRepoTestCase):
    """main() must block (exit 1) when the incremental diff cannot be computed,
    and block on an unresolvable base ref in CI (TARGET_BRANCH set) while still
    skipping it on an offline developer box."""

    def setUp(self):
        super().setUp()
        os.makedirs(os.path.join(self.tmp, "build"), exist_ok=True)
        with open(os.path.join(self.tmp, "build", "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump([], fp)
        self._write("src/foo.cc", "int a;\nint b;\n")
        self._commit("src/foo.cc")

    def _run_main(self, *extra):
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            argv = ["clang_tidy_check.py", "--build-dir", "build"] + list(extra)
            with unittest.mock.patch.object(sys, "argv", argv):
                return ctc.main()
        finally:
            os.chdir(old)

    def test_merge_base_unreachable_blocks_in_ci_skips_locally(self):
        # same layering as the unresolvable base ref: CI blocks, a local box
        # that cannot heal its shallow clone (offline) only warns and skips
        with unittest.mock.patch.object(ctc.shutil, "which", return_value="/usr/bin/clang-tidy"), \
             unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="origin/master"), \
             unittest.mock.patch.object(ctc, "ensure_merge_base", return_value=""):
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}):
                self.assertEqual(self._run_main(), 1)
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                self.assertEqual(self._run_main(), 0)

    def test_changed_files_diff_failure_blocks(self):
        with unittest.mock.patch.object(ctc.shutil, "which", return_value="/usr/bin/clang-tidy"), \
             unittest.mock.patch.object(ctc, "resolve_base_ref", return_value=self.base_ref), \
             unittest.mock.patch.object(ctc, "ensure_merge_base", return_value=self.base_ref), \
             unittest.mock.patch.object(ctc, "get_changed_files", return_value=None):
            self.assertEqual(self._run_main(), 1)

    def test_unresolvable_base_ref_blocks_in_ci_skips_locally(self):
        with unittest.mock.patch.object(ctc.shutil, "which", return_value="/usr/bin/clang-tidy"), \
             unittest.mock.patch.object(ctc, "resolve_base_ref", return_value=""):
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}):
                self.assertEqual(self._run_main(), 1)
            # empty (not deleted) TARGET_BRANCH selects the local-box layer
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                self.assertEqual(self._run_main(), 0)

    def test_automatic_base_uses_default_ref_without_explicit_mode(self):
        with unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"), \
             unittest.mock.patch.object(ctc, "default_base_ref", return_value="upstream/target"), \
             unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="") as resolve:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                self.assertEqual(self._run_main(), 0)
        resolve.assert_called_once_with("upstream/target", explicit=False)

    def test_disappeared_compile_db_blocks(self):
        # The database disappears between the existence check and loading;
        # main must block instead of silently skipping the changed sources.
        with unittest.mock.patch.object(ctc.shutil, "which", return_value="/usr/bin/clang-tidy"), \
             unittest.mock.patch.object(ctc, "resolve_base_ref", return_value=self.base_ref), \
             unittest.mock.patch.object(ctc, "ensure_merge_base", return_value=self.base_ref), \
             unittest.mock.patch.object(ctc, "get_changed_files", return_value=["src/foo.cc"]), \
             unittest.mock.patch.object(ctc, "load_compile_db", return_value=None):
            self.assertEqual(self._run_main(), 1)

    def test_per_file_added_diff_failure_blocks(self):
        # a per-file added-line diff failure must reach the diff_failed
        # blocking branch (never be mistaken for "no added lines")
        compile_db = {ctc.norm_path(os.path.join(self.tmp, "src/foo.cc")): [ctc.norm_path(self.tmp)]}
        with unittest.mock.patch.object(ctc.shutil, "which", return_value="/usr/bin/clang-tidy"), \
             unittest.mock.patch.object(ctc, "resolve_base_ref", return_value=self.base_ref), \
             unittest.mock.patch.object(ctc, "ensure_merge_base", return_value=self.base_ref), \
             unittest.mock.patch.object(ctc, "get_changed_files", return_value=["src/foo.cc"]), \
             unittest.mock.patch.object(ctc, "load_compile_db", return_value=compile_db), \
             unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value=None):
            self.assertEqual(self._run_main(), 1)

    def test_ensure_merge_base_unshallow_fallback(self):
        # deepen walks first-parent chains and cannot reach merge-ref parents
        # that are not advertised as refs; the unshallow last resort must be
        # attempted and must win
        calls = []

        def fake_run(cmd, cwd=None, timeout=None):
            calls.append(list(cmd))
            if cmd[1] == "merge-base":
                unshallowed = any("--unshallow" in cc for cc in calls[:-1])
                rc, out = (0, "abc123\n") if unshallowed else (1, "")
                return subprocess.CompletedProcess(args=[], returncode=rc, stdout=out, stderr="")
            if cmd[1] == "rev-parse" and "--is-shallow-repository" in cmd:
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="true\n", stderr="")
            if cmd[1] == "remote":
                return subprocess.CompletedProcess(args=[], returncode=0, stdout="https://example.com/x.git\n", stderr="")
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with unittest.mock.patch.object(ctc, "run", side_effect=fake_run):
            self.assertEqual(ctc.ensure_merge_base("origin/master", self.tmp), "abc123")
        self.assertTrue(any("--unshallow" in cc for cc in calls))


class TestParseWarnings(unittest.TestCase):
    WARN_OWN = "src/foo.cc:42:7: warning: function has 7 parameters (threshold 6) [readability-function-size]"
    WARN_HEADER = "include/proj/bar.h:10:5: warning: function is too complex [readability-function-cognitive-complexity]"
    WARN_OTHER_CHECK = "src/foo.cc:99:1: warning: use a trailing return type [modernize-use-trailing-return-type]"
    WARN_ERROR_LINE = "error: unable to handle compilation, expected exactly one compiler job in ''"

    def test_yields_file_line_check_for_target_checks_only(self):
        out = list(ctc.parse_warnings(
            "\n".join([self.WARN_OWN, self.WARN_HEADER, self.WARN_OTHER_CHECK, self.WARN_ERROR_LINE])))
        self.assertEqual(out, [
            ("src/foo.cc", 42, "readability-function-size"),
            ("include/proj/bar.h", 10, "readability-function-cognitive-complexity"),
        ])

    def test_ignores_non_warning_lines(self):
        out = list(ctc.parse_warnings("1 warning generated.\nSuppressed 1 warnings.\n" + self.WARN_OTHER_CHECK))
        self.assertEqual(out, [])

    def test_windows_drive_letter_path_is_parsed(self):
        # clang-tidy on Windows reports absolute paths like D:\repo\src\foo.cc
        # or D:/repo/src/foo.cc; the file field must survive the drive colon
        for path in ("D:\\repo\\src\\foo.cc:42:7: warning: function has 7 parameters [readability-function-size]",
                     "D:/repo/src/foo.cc:42:7: warning: function has 7 parameters [readability-function-size]"):
            out = list(ctc.parse_warnings(path))
            self.assertEqual(out, [("D:\\repo\\src\\foo.cc" if "\\" in path else "D:/repo/src/foo.cc", 42, "readability-function-size")])

    def test_relative_warning_path_matches_compilation_directory(self):
        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "src", "a.cpp")
            compile_dir = os.path.join(root, "nested")
            os.makedirs(compile_dir)
            self.assertTrue(ctc.warning_matches_source("../src/a.cpp", source, [compile_dir]))
            self.assertFalse(ctc.warning_matches_source("../src/other.cpp", source, [compile_dir]))

    def test_absolute_warning_for_another_source_does_not_match(self):
        with tempfile.TemporaryDirectory() as root:
            source = os.path.join(root, "src", "a.cpp")
            other = os.path.join(root, "src", "other.cpp")
            self.assertFalse(ctc.warning_matches_source(other, source, [root]))
            self.assertTrue(ctc.warning_matches_source(source, source, [root]))


class TestDefaultBaseRef(unittest.TestCase):
    def test_defaults_to_upstream_master(self):
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ctc.default_base_ref(), "upstream/master")

    def test_target_branch_selects_upstream_remote(self):
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "dev"}, clear=True):
            self.assertEqual(ctc.default_base_ref(), "upstream/dev")


class TestResolveBaseRefExplicitLocalBranch(GitRepoTestCase):
    def test_local_branch_with_slash_is_used_as_is(self):
        # an explicitly passed local branch containing '/' must not be
        # silently replaced by the upstream/origin fallback
        _git(["branch", "feature/x"], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(ctc.resolve_base_ref("feature/x"), "feature/x")
        finally:
            os.chdir(old)


class TestResolveBaseRefFork(GitRepoTestCase):
    def test_explicit_canonical_ref_is_fetched_and_refreshed(self):
        _git(["branch", "-M", "master"], self.tmp)
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        original_run = ctc.run
        fetches = []

        def local_canonical_fetch(cmd, cwd=None, timeout=None):
            if cmd[:2] == ["git", "fetch"]:
                fetches.append(cmd)
                self.assertEqual(cmd[4], "https://gitcode.com/cann/hcomm.git")
                cmd = list(cmd)
                cmd[4] = self.tmp
            return original_run(cmd, cwd=cwd, timeout=timeout)

        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            for cached in (False, True):
                for full in (False, True):
                    with self.subTest(cached=cached, full=full):
                        ref = "refs/remotes/gitcode-upstream/master"
                        _git(["update-ref", "-d", ref], self.tmp)
                        if cached:
                            _git(["update-ref", ref, self.base_ref], self.tmp)
                        requested = ref if full else "gitcode-upstream/master"
                        with unittest.mock.patch.object(ctc, "run", side_effect=local_canonical_fetch):
                            with unittest.mock.patch.object(ctc.log, "warning") as warning:
                                self.assertEqual(ctc.resolve_base_ref(requested, explicit=True), requested)
                                warning.assert_not_called()
                        self.assertEqual(_git(["rev-parse", ref], self.tmp).stdout.strip(), self.base_ref)
            self.assertEqual(len(fetches), 4)
        finally:
            os.chdir(old)

    def test_explicit_canonical_cached_ref_warns_only_on_real_fetch_failure(self):
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/gitcode-upstream/master", self.base_ref], self.tmp)
        fetches = []
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with self._offline_and_capture(fetches=fetches) as logs:
                self.assertEqual(ctc.resolve_base_ref("gitcode-upstream/master", explicit=True), "gitcode-upstream/master")
            self.assertIn("possibly stale", " ".join(logs.output))
            self.assertEqual([cmd[4] for cmd in fetches], ["https://gitcode.com/cann/hcomm.git"])
        finally:
            os.chdir(old)

    def test_explicit_local_canonical_named_branch_is_preserved(self):
        _git(["branch", "gitcode-upstream/local"], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.object(ctc, "run", side_effect=self._guard_network(strict=True)):
                self.assertEqual(ctc.resolve_base_ref("gitcode-upstream/local", explicit=True), "gitcode-upstream/local")
        finally:
            os.chdir(old)

    def test_existing_explicit_canonical_ref_survives_unknown_repository(self):
        _git(["update-ref", "refs/remotes/gitcode-upstream/master", self.base_ref], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            for url in (None, "https://mirror.example/hcomm.git",
                        "https://gitcode.com/fork/hcomm.git?token=example"):
                with self.subTest(url=url):
                    _git(["remote", "remove", "origin"], self.tmp)
                    if url:
                        _git(["remote", "add", "origin", url], self.tmp)
                    for requested in ("gitcode-upstream/master", "refs/remotes/gitcode-upstream/master"):
                        fetches = []
                        with self._offline_and_capture(strict=not url or "?" not in url, fetches=fetches) as logs:
                            self.assertEqual(ctc.resolve_base_ref(requested, explicit=True), requested)
                        self.assertIn("possibly stale", " ".join(logs.output))
                        if url and "?" in url:
                            self.assertEqual([cmd[4] for cmd in fetches], ["https://gitcode.com/cann/hcomm.git"])
        finally:
            os.chdir(old)

    def _guard_network(self, strict=False, fetches=None):
        original_run = ctc.run

        def run_without_fetch(cmd, cwd=None, timeout=None):
            if cmd[:2] == ["git", "fetch"]:
                self.assertEqual(timeout, ctc.FETCH_TIMEOUT)
                self.assertIn("--no-tags", cmd)
                if fetches is not None:
                    fetches.append(list(cmd))
                if strict:
                    self.fail("unexpected network fetch")
                return subprocess.CompletedProcess(cmd, 1, "", "offline")
            if timeout is not None:
                return original_run(cmd, cwd=cwd, timeout=timeout)
            return original_run(cmd, cwd=cwd)

        return run_without_fetch

    @contextmanager
    def _offline_and_capture(self, level="WARNING", strict=False, fetches=None):
        with unittest.mock.patch.object(ctc, "run", side_effect=self._guard_network(strict, fetches)):
            with self.assertLogs(ctc.log, level=level) as messages:
                yield messages

    def test_cached_upstream_refreshes_or_warns_when_offline(self):
        self.assertEqual(_git(["branch", "-M", "master"], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "upstream", self.tmp], self.tmp).returncode, 0)
        self.assertEqual(_git(["update-ref", "refs/remotes/upstream/master", self.base_ref], self.tmp).returncode, 0)
        self._write("src/new.cc", "int newer;\n")
        self._commit("src/new.cc")
        newest = _git(["rev-parse", "HEAD"], self.tmp).stdout.strip()
        self.assertNotEqual(newest, self.base_ref)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                self.assertEqual(ctc.resolve_base_ref("upstream/master"), "upstream/master")
                self.assertEqual(_git(["rev-parse", "upstream/master"], self.tmp).stdout.strip(), newest)
                self.assertEqual(_git(["update-ref", "refs/remotes/upstream/master", self.base_ref], self.tmp).returncode, 0)
                with self._offline_and_capture() as logs:
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "upstream/master")
                self.assertIn("possibly stale", " ".join(logs.output))
                self.assertEqual(_git(["rev-parse", "upstream/master"], self.tmp).stdout.strip(), self.base_ref)
        finally:
            os.chdir(old)

    def test_removed_remote_tracking_ref_is_not_automatic_base(self):
        self.assertEqual(_git(["update-ref", "refs/remotes/upstream/master", self.base_ref], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with unittest.mock.patch.object(ctc, "fetch_canonical_target", return_value=""):
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
        finally:
            os.chdir(old)

    def test_non_gitcode_mirror_remains_eligible_as_automatic_base(self):
        self.assertEqual(_git(["branch", "-M", "master"], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "origin", self.tmp], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                self.assertEqual(ctc.resolve_base_ref("upstream/master"), "origin/master")
        finally:
            os.chdir(old)

    def test_cached_unsupported_upstream_is_not_automatic_base(self):
        url = "https://gitcode.com/developer/hcomm.git?token=placeholder"
        _git(["remote", "add", "upstream", url], self.tmp)
        _git(["update-ref", "refs/remotes/upstream/master", self.base_ref], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}), \
                 unittest.mock.patch.object(ctc, "fetch_canonical_target", return_value=""), \
                 self._offline_and_capture(strict=True):
                self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
        finally:
            os.chdir(old)

    def test_unsupported_gitcode_remote_is_not_automatic_base(self):
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            for url in ("https://gitcode.com/fork/hcomm.git?token=example",
                        "https://gitcode.com/group/subgroup/hcomm.git",
                        "git://gitcode.com/fork/hcomm.git"):
                with self.subTest(url=url):
                    _git(["remote", "remove", "origin"], self.tmp)
                    _git(["remote", "add", "origin", url], self.tmp)
                    _git(["update-ref", "refs/remotes/origin/master", self.base_ref], self.tmp)
                    fetches = []
                    with self._offline_and_capture(strict="?" not in url, fetches=fetches):
                        self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
                    if "?" in url:
                        self.assertEqual([cmd[4] for cmd in fetches], ["https://gitcode.com/cann/hcomm.git"])
        finally:
            os.chdir(old)

    def test_missing_explicit_remote_ref_is_fetched_from_that_remote(self):
        self.assertEqual(_git(["branch", "explicit-target"], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "origin", self.tmp], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(ctc.resolve_base_ref("origin/explicit-target", explicit=True), "origin/explicit-target")
        finally:
            os.chdir(old)

    def test_existing_explicit_remote_ref_is_refreshed(self):
        self.assertEqual(_git(["branch", "explicit-target"], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "origin", self.tmp], self.tmp).returncode, 0)
        self.assertEqual(_git(["fetch", "origin", "explicit-target:refs/remotes/origin/explicit-target"], self.tmp).returncode, 0)
        self._write("src/new.cc", "int later;\n")
        self._commit("src/new.cc")
        new_head = _git(["rev-parse", "HEAD"], self.tmp).stdout.strip()
        self.assertEqual(_git(["branch", "-f", "explicit-target", new_head], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(ctc.resolve_base_ref("origin/explicit-target", explicit=True), "origin/explicit-target")
            self.assertEqual(_git(["rev-parse", "origin/explicit-target"], self.tmp).stdout.strip(), new_head)
        finally:
            os.chdir(old)

    def test_explicit_remote_ref_warns_and_uses_cached_ref_when_offline(self):
        self.assertEqual(_git(["update-ref", "refs/remotes/origin/explicit-target", self.base_ref], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with self._offline_and_capture() as logs:
                self.assertEqual(ctc.resolve_base_ref("origin/explicit-target", explicit=True), "origin/explicit-target")
                self.assertIn("possibly stale", " ".join(logs.output))
        finally:
            os.chdir(old)

    def test_explicit_local_branch_with_remote_name_is_not_refreshed(self):
        self.assertEqual(_git(["branch", "origin/local"], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "origin", self.tmp], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.object(ctc, "run", side_effect=self._guard_network(strict=True)):
                self.assertEqual(ctc.resolve_base_ref("origin/local", explicit=True), "origin/local")
        finally:
            os.chdir(old)

    def test_missing_explicit_full_remote_ref_is_fetched(self):
        branch = "explicit/target"
        ref = "refs/remotes/origin/" + branch
        self.assertEqual(_git(["branch", branch], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "origin", self.tmp], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(ctc.resolve_base_ref(ref, explicit=True), ref)
            self.assertEqual(_git(["rev-parse", ref], self.tmp).stdout.strip(), self.base_ref)
        finally:
            os.chdir(old)

    def test_existing_explicit_full_remote_ref_is_refreshed(self):
        branch = "explicit/target"
        ref = "refs/remotes/origin/" + branch
        self.assertEqual(_git(["branch", branch], self.tmp).returncode, 0)
        self.assertEqual(_git(["remote", "add", "origin", self.tmp], self.tmp).returncode, 0)
        self.assertEqual(_git(["update-ref", ref, self.base_ref], self.tmp).returncode, 0)
        self._write("src/new.cc", "int later;\n")
        self._commit("src/new.cc")
        new_head = _git(["rev-parse", "HEAD"], self.tmp).stdout.strip()
        self.assertNotEqual(new_head, self.base_ref)
        self.assertEqual(_git(["branch", "-f", branch, new_head], self.tmp).returncode, 0)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            self.assertEqual(ctc.resolve_base_ref(ref, explicit=True), ref)
            self.assertEqual(_git(["rev-parse", ref], self.tmp).stdout.strip(), new_head)
        finally:
            os.chdir(old)

    def test_explicit_full_remote_ref_warns_and_keeps_cached_ref_when_offline(self):
        ref = "refs/remotes/origin/explicit/target"
        self.assertEqual(_git(["update-ref", ref, self.base_ref], self.tmp).returncode, 0)
        fetches = []
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with self._offline_and_capture(fetches=fetches) as logs:
                self.assertEqual(ctc.resolve_base_ref(ref, explicit=True), ref)
            self.assertIn("possibly stale", " ".join(logs.output))
            self.assertEqual(fetches, [["git", "fetch", "--quiet", "--no-tags", "origin",
                                       "+refs/heads/explicit/target:" + ref]])
            self.assertEqual(_git(["rev-parse", ref], self.tmp).stdout.strip(), self.base_ref)
        finally:
            os.chdir(old)

    def test_main_rejects_missing_explicit_base(self):
        self._write("build/compile_commands.json", "[]")
        old = os.getcwd()
        try:
            with unittest.mock.patch.object(sys, "argv", ["clang_tidy_check.py", "--base-ref", "origin/missing"]):
                with unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp):
                    with unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"):
                        with unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="") as resolve:
                            self.assertEqual(ctc.main(), 1)
                            resolve.assert_called_once_with("origin/missing", explicit=True)
        finally:
            os.chdir(old)

    def test_main_rejects_empty_explicit_base(self):
        self._write("build/compile_commands.json", "[]")
        old = os.getcwd()
        try:
            with unittest.mock.patch.object(sys, "argv", ["clang_tidy_check.py", "--base-ref", ""]):
                with unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp):
                    with unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"):
                        self.assertEqual(ctc.main(), 1)
        finally:
            os.chdir(old)

    def test_missing_explicit_fork_ref_never_uses_canonical_fallback(self):
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)

        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.object(ctc, "run", side_effect=self._guard_network()):
                with unittest.mock.patch.object(ctc, "fetch_canonical_target") as canonical:
                    self.assertEqual(ctc.resolve_base_ref("origin/missing", explicit=True), "")
                    canonical.assert_not_called()
        finally:
            os.chdir(old)

    def test_fallback_warns_when_canonical_remote_refresh_fails(self):
        _git(["remote", "add", "origin", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/origin/master", self.base_ref], self.tmp)

        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with self._offline_and_capture() as logs:
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "origin/master")
                    self.assertIn("failed to refresh origin/master", logs.output[0])
        finally:
            os.chdir(old)

    def test_gitcode_remote_rejects_query_and_fragment(self):
        self.assertEqual(ctc.parse_gitcode_remote("https://gitcode.com/cann/hcomm.git"), ("cann", "hcomm"))
        self.assertIsNone(ctc.parse_gitcode_remote("https://gitcode.com/cann/hcomm.git?token=example"))
        self.assertIsNone(ctc.parse_gitcode_remote("https://gitcode.com/cann/hcomm#fragment"))

    def test_gitcode_ssh_aliases_classify_canonical_and_fork_remotes(self):
        for scheme in ("git+ssh", "ssh+git"):
            for owner in ("cann", "developer"):
                url = f"{scheme}://git@gitcode.com:22/{owner}/hcomm.git"
                with self.subTest(scheme=scheme, owner=owner):
                    self.assertEqual(ctc.parse_gitcode_remote(url), (owner, "hcomm"))
                    self.assertEqual(ctc.is_fork_gitcode_remote(url), owner != "cann")
                    self.assertFalse(ctc.is_unrecognized_gitcode_remote(url))

    def test_gitcode_ssh_aliases_reject_query_and_fragment(self):
        for scheme in ("git+ssh", "ssh+git"):
            for suffix in ("?view=raw", "#fragment"):
                url = f"{scheme}://git@gitcode.com/cann/hcomm.git{suffix}"
                with self.subTest(scheme=scheme, suffix=suffix):
                    self.assertIsNone(ctc.parse_gitcode_remote(url))
                    self.assertTrue(ctc.is_unrecognized_gitcode_remote(url))

    def test_ssh_alias_fork_refs_are_not_automatic_bases(self):
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            for remote in ("upstream", "origin"):
                _git(["remote", "add", remote, "ssh://git@gitcode.com/developer/hcomm.git"], self.tmp)
                _git(["update-ref", f"refs/remotes/{remote}/master", self.base_ref], self.tmp)
                for scheme in ("git+ssh", "ssh+git"):
                    _git(["remote", "set-url", remote,
                          f"{scheme}://git@gitcode.com/developer/hcomm.git"], self.tmp)
                    with self.subTest(scheme=scheme, remote=remote):
                        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                            with self._offline_and_capture(level="INFO"):
                                self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
                _git(["remote", "remove", remote], self.tmp)
        finally:
            os.chdir(old)

    def test_offline_fork_without_cached_target_returns_empty(self):
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        fetches = []
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with unittest.mock.patch.object(ctc, "run", side_effect=self._guard_network(fetches=fetches)):
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
            self.assertEqual([cmd[4] for cmd in fetches], ["https://gitcode.com/cann/hcomm.git"])
        finally:
            os.chdir(old)

    def test_existing_origin_fork_is_not_an_automatic_base(self):
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/origin/master", self.base_ref], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.object(ctc, "refresh_tracking_ref", return_value="") as refresh:
                with unittest.mock.patch.object(ctc, "fetch_canonical_target", return_value=""):
                    self.assertEqual(ctc.resolve_base_ref("origin/master"), "")
            refresh.assert_not_called()
        finally:
            os.chdir(old)

    def test_upstream_fork_ref_is_not_used_as_canonical(self):
        _git(["remote", "add", "upstream", "ssh://git@gitcode.com:22/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/upstream/master", self.base_ref], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with self._offline_and_capture(level="INFO") as messages:
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
                    self.assertTrue(any("skip fork or unsupported upstream remote" in line
                                        for line in messages.output))
        finally:
            os.chdir(old)

    def test_offline_fork_with_stale_origin_ref_is_not_used(self):
        _git(["remote", "add", "origin", "ssh://git@gitcode.com:22/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/origin/master", self.base_ref], self.tmp)
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with self._offline_and_capture(level="INFO") as messages:
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "")
                    self.assertTrue(any("skip fork remote origin" in line for line in messages.output))
        finally:
            os.chdir(old)

    def test_offline_fork_reuses_cached_canonical_target(self):
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/gitcode-upstream/master", self.base_ref], self.tmp)
        fetches = []
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with self._offline_and_capture(fetches=fetches) as logs:
                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), "gitcode-upstream/master")
                self.assertIn("failed to refresh gitcode-upstream/master", " ".join(logs.output))
                self.assertIn("possibly stale", " ".join(logs.output))
                self.assertEqual([cmd[4] for cmd in fetches], ["https://gitcode.com/cann/hcomm.git"])
        finally:
            os.chdir(old)

    def test_fork_origin_uses_canonical_fetch_or_skips(self):
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            for url in ("https://gitcode.com/developer/hcomm.git", "git@gitcode.com:developer/hcomm.git"):
                _git(["remote", "remove", "origin"], self.tmp)
                _git(["remote", "add", "origin", url], self.tmp)
                self.assertEqual(_git(["update-ref", "refs/remotes/origin/master", self.base_ref], self.tmp).returncode, 0)
                for fetch_result in ("gitcode-upstream/master", ""):
                    with self.subTest(url=url, fetch_result=fetch_result):
                        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                            with unittest.mock.patch.object(ctc, "run", side_effect=self._guard_network()):
                                with unittest.mock.patch.object(ctc, "fetch_canonical_target", return_value=fetch_result) as fetch:
                                    self.assertEqual(ctc.resolve_base_ref("upstream/master"), fetch_result)
                                    fetch.assert_called_once_with("master")
        finally:
            os.chdir(old)

    def test_explicit_fork_base_remains_explicit(self):
        _git(["remote", "add", "origin", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/origin/master", self.base_ref], self.tmp)
        original_run = ctc.run

        def run_without_network(cmd, cwd=None, timeout=None):
            if cmd[:2] == ["git", "fetch"]:
                self.assertEqual(timeout, ctc.FETCH_TIMEOUT)
                self.assertIn("--no-tags", cmd)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            if timeout is not None:
                return original_run(cmd, cwd=cwd, timeout=timeout)
            return original_run(cmd, cwd=cwd)

        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.object(ctc, "run", side_effect=run_without_network):
                with unittest.mock.patch.object(ctc, "fetch_canonical_target") as fetch:
                    self.assertEqual(ctc.resolve_base_ref("origin/master", explicit=True), "origin/master")
                    fetch.assert_not_called()
        finally:
            os.chdir(old)

    def _canonical_origin(self):
        original_run = ctc.run

        def canonical_url(cmd, cwd=None, timeout=None):
            if cmd == ["git", "remote", "get-url", "origin"]:
                return subprocess.CompletedProcess(cmd, 0, "https://gitcode.com/cann/hcomm.git\n", "")
            if cmd[:2] == ["git", "fetch"]:
                self.assertEqual(timeout, ctc.FETCH_TIMEOUT)
                self.assertIn("--no-tags", cmd)
            if timeout is not None:
                return original_run(cmd, cwd=cwd, timeout=timeout)
            return original_run(cmd, cwd=cwd)

        return canonical_url

    def test_canonical_origin_is_used(self):
        _git(["branch", "-M", "master"], self.tmp)
        _git(["remote", "add", "origin", self.tmp], self.tmp)

        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with unittest.mock.patch.object(ctc, "run", side_effect=self._canonical_origin()):
                    with unittest.mock.patch.object(ctc, "fetch_canonical_target") as fetch:
                        self.assertEqual(ctc.resolve_base_ref("upstream/master"), "origin/master")
                        fetch.assert_not_called()
        finally:
            os.chdir(old)

    def test_existing_upstream_fork_falls_back_to_canonical_origin(self):
        _git(["branch", "-M", "master"], self.tmp)
        _git(["remote", "add", "origin", self.tmp], self.tmp)
        _git(["remote", "add", "upstream", "https://gitcode.com/developer/hcomm.git"], self.tmp)
        _git(["update-ref", "refs/remotes/upstream/master", self.base_ref], self.tmp)

        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}):
                with unittest.mock.patch.object(ctc, "run", side_effect=self._canonical_origin()):
                    with unittest.mock.patch.object(ctc, "fetch_canonical_target") as fetch:
                        self.assertEqual(ctc.resolve_base_ref("upstream/master"), "origin/master")
                        fetch.assert_not_called()
        finally:
            os.chdir(old)


class TestDetectRepoBasename(GitRepoTestCase):
    def _in_repo(self, fn):
        old = os.getcwd()
        os.chdir(self.tmp)
        try:
            return fn()
        finally:
            os.chdir(old)

    def test_canonical_https_url(self):
        _git(["remote", "add", "origin", "https://gitcode.com/cann/hccl.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hccl")

    def test_explicit_checkout_root_controls_repository_identity(self):
        _git(["remote", "add", "origin", "https://gitcode.com/cann/root-fixture.git"], self.tmp)
        self.assertEqual(ctc.detect_repo_basename(self.tmp), "root-fixture")

    def test_fork_url_with_token(self):
        _git(["remote", "add", "origin", "https://user:token@gitcode.com/yanzhenghang/hccl.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hccl")

    def test_ssh_url(self):
        _git(["remote", "add", "origin", "git@gitcode.com:cann/hccl.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hccl")

    def test_no_gitcode_remote_returns_empty(self):
        _git(["remote", "add", "origin", "https://mirror.example.com/team/hccl.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "")

    def test_custom_named_canonical_remote(self):
        _git(["remote", "add", "cann", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        _git(["config", "branch.master.remote", "cann"], self.tmp)
        _git(["config", "branch.master.merge", "refs/heads/master"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hcomm")

    def test_untracked_single_canonical_remote_cannot_establish_checkout_identity(self):
        _git(["remote", "add", "fork", "https://gitcode.com/contributor/hcomm.git"], self.tmp)
        _git(["config", "branch.master.remote", "fork"], self.tmp)
        _git(["config", "branch.master.merge", "refs/heads/master"], self.tmp)
        _git(["remote", "add", "community", "https://gitcode.com/cann/community.git"], self.tmp)
        with self.assertLogs(ctc.log, level="WARNING"):
            self.assertEqual(self._in_repo(ctc.detect_repo_basename), "")

    def test_renamed_fork_without_repository_association_is_ambiguous(self):
        _git(["remote", "add", "origin", "https://gitcode.com/contributor/hcomm_fork.git"], self.tmp)
        _git(["remote", "add", "cann", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        with self.assertLogs(ctc.log, level="WARNING"):
            self.assertEqual(self._in_repo(ctc.detect_repo_basename), "")

    def test_unassociated_canonical_repositories_are_ambiguous(self):
        _git(["remote", "add", "z", "https://gitcode.com/cann/last.git"], self.tmp)
        _git(["remote", "add", "a", "https://gitcode.com/cann/first.git"], self.tmp)
        with self.assertLogs(ctc.log, level="WARNING"):
            self.assertEqual(self._in_repo(ctc.detect_repo_basename), "")

    def test_named_canonical_upstream_wins_over_sibling(self):
        _git(["remote", "add", "origin", "https://gitcode.com/contributor/hcomm_fork.git"], self.tmp)
        _git(["remote", "add", "upstream", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        _git(["remote", "add", "a-sibling", "https://gitcode.com/cann/hccl.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hcomm")

    def test_named_canonical_origin_wins_over_sibling(self):
        _git(["remote", "add", "origin", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        _git(["remote", "add", "a-sibling", "https://gitcode.com/cann/community.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hcomm")

    def test_matching_custom_canonical_wins_over_sibling(self):
        _git(["remote", "add", "origin", "https://gitcode.com/contributor/hcomm.git"], self.tmp)
        _git(["remote", "add", "a-sibling", "https://gitcode.com/cann/hccl.git"], self.tmp)
        _git(["remote", "add", "z-canonical", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hcomm")

    def test_tracked_custom_canonical_supports_renamed_fork(self):
        _git(["remote", "add", "origin", "https://gitcode.com/contributor/hcomm_fork.git"], self.tmp)
        _git(["remote", "add", "cann", "https://gitcode.com/cann/hcomm.git"], self.tmp)
        _git(["remote", "add", "a-sibling", "https://gitcode.com/cann/hccl.git"], self.tmp)
        _git(["config", "branch.master.remote", "cann"], self.tmp)
        _git(["config", "branch.master.merge", "refs/heads/master"], self.tmp)
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hcomm")

    def test_fork_with_only_sibling_remote_is_ambiguous(self):
        _git(["remote", "add", "origin", "https://gitcode.com/contributor/hcomm.git"], self.tmp)
        for name in ("hccl", "community"):
            with self.subTest(sibling=name):
                _git(["remote", "add", name, "https://gitcode.com/cann/" + name + ".git"], self.tmp)
                try:
                    with self.assertLogs(ctc.log, level="WARNING"):
                        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "")
                finally:
                    _git(["remote", "remove", name], self.tmp)

    def test_ambiguous_identity_does_not_fetch_or_reuse_cached_canonical_ref(self):
        _git(["remote", "add", "origin", "https://gitcode.com/contributor/hcomm.git"], self.tmp)
        _git(["remote", "add", "hccl", "https://gitcode.com/cann/hccl.git"], self.tmp)
        _git(["update-ref", "refs/remotes/gitcode-upstream/master", self.base_ref], self.tmp)
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": "master"}), \
             unittest.mock.patch.object(ctc, "refresh_tracking_ref") as refresh:
            with self.assertLogs(ctc.log, level="WARNING"):
                self.assertEqual(self._in_repo(lambda: ctc.resolve_base_ref("upstream/master")), "")
        refresh.assert_not_called()
        self.assertEqual(_git(["rev-parse", "gitcode-upstream/master"], self.tmp).stdout.strip(), self.base_ref)

    def test_non_gitcode_origin_does_not_authorize_sibling_canonical(self):
        _git(["remote", "add", "origin", "https://mirror.example.com/team/hcomm.git"], self.tmp)
        _git(["remote", "add", "community", "https://gitcode.com/cann/community.git"], self.tmp)
        with self.assertLogs(ctc.log, level="WARNING"):
            self.assertEqual(self._in_repo(ctc.detect_repo_basename), "")

    def test_query_and_fragment_only_affect_remote_selection(self):
        url = "https://gitcode.com/cann/hcomm.git?token=test#fragment"
        _git(["remote", "add", "origin", url], self.tmp)
        self.assertIsNone(ctc.parse_gitcode_remote(url))
        self.assertTrue(ctc.is_unrecognized_gitcode_remote(url))
        self.assertEqual(self._in_repo(ctc.detect_repo_basename), "hcomm")

    def test_query_remote_uses_clean_canonical_fallback(self):
        _git(["remote", "add", "origin", "https://gitcode.com/cann/hcomm.git?token=test"], self.tmp)
        with unittest.mock.patch.dict(os.environ, {"TARGET_BRANCH": ""}), \
             unittest.mock.patch.object(ctc, "refresh_tracking_ref", return_value="gitcode-upstream/master") as refresh:
            self.assertEqual(self._in_repo(lambda: ctc.resolve_base_ref("upstream/master")), "gitcode-upstream/master")
        refresh.assert_called_once_with("https://gitcode.com/cann/hcomm.git", "master", "gitcode-upstream/master")


class TestRunWithTimeout(unittest.TestCase):
    def test_timeout_becomes_failed_command(self):
        # a hung remote must surface as a non-zero return code, not as an
        # unhandled exception that crashes the gate
        def fake_run(args, **kwargs):
            raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs.get("timeout"))
        with unittest.mock.patch.object(ctc.subprocess, "run", side_effect=fake_run):
            r = ctc.run(["git", "fetch", "origin"], timeout=1)
        self.assertEqual(r.returncode, 124)
        self.assertEqual(r.stderr, "timeout after 1s")


class TestRunClangTidy(unittest.TestCase):
    def test_retry_preparation_error_preserves_output_and_blocks(self):
        message = "Skipping file.cc. Compile command not found.\n"
        for error in (OSError("database disappeared"), ValueError("bad db")):
            for returncode in (0, 2):
                with self.subTest(error=type(error).__name__, returncode=returncode):
                    result = subprocess.CompletedProcess([], returncode, "", message)
                    with unittest.mock.patch.object(ctc, "run_tool", return_value=result) as tool, \
                         unittest.mock.patch.object(ctc, "retry_with_normalized_database", side_effect=error), \
                         self.assertLogs(ctc.log, level="WARNING") as logs:
                        self.assertEqual(ctc.run_clang_tidy("file.cc", "/build", "/config"),
                                         (message, returncode or 1))
                    self.assertEqual(tool.call_count, 1)
                    self.assertIn("cannot prepare compilation database retry", "\n".join(logs.output))

    def test_database_becomes_invalid_before_retry(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "compile_commands.json"
            message = "Skipping file.cc. Compile command not found.\n"
            for invalid in ({"entries": []}, ["not-a-dict"]):
                with self.subTest(invalid=invalid):
                    path.write_text(json.dumps([{"file": "file.cc", "directory": root}]), encoding="utf-8")
                    self.assertIn(ctc.norm_path(os.path.join(root, "file.cc")), ctc.load_compile_db(root))

                    def invalidate_database(cmd, cwd=None):
                        path.write_text(json.dumps(invalid), encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, "", message)

                    with unittest.mock.patch.object(ctc, "run_tool", side_effect=invalidate_database) as tool, \
                         self.assertLogs(ctc.log, level="WARNING") as logs:
                        self.assertEqual(ctc.run_clang_tidy("file.cc", root, "/config"), (message, 1))
                    self.assertEqual(tool.call_count, 1)
                    self.assertIn("cannot prepare compilation database retry", "\n".join(logs.output))

    def test_retry_rejects_non_array_or_non_object_database(self):
        with tempfile.TemporaryDirectory() as root:
            for invalid in ({"entries": []}, ["not-a-dict"]):
                with self.subTest(invalid=invalid):
                    (Path(root) / "compile_commands.json").write_text(json.dumps(invalid), encoding="utf-8")
                    with unittest.mock.patch.object(ctc, "run_tool") as tool, \
                         self.assertRaisesRegex(ValueError, "invalid compilation database"):
                        ctc.retry_with_normalized_database("file.cc", root, "/config")
                    tool.assert_not_called()

    def test_skip_and_actual_failure_have_distinct_diagnostics(self):
        with self.assertLogs(ctc.log, level="WARNING") as logs:
            ctc.log_source_analysis_failure("/src/a.cc", 1, "Skipping /src/a.cc. Compile command not found.\n")
        self.assertIn("skipped /src/a.cc: no matching compile command", logs.output[0])
        self.assertNotIn("exited", logs.output[0])
        with self.assertLogs(ctc.log, level="WARNING") as logs:
            ctc.log_source_analysis_failure("/src/a.cc", 2, "fatal error")
        self.assertIn("exited 2", logs.output[0])

    def test_missing_compile_command_is_failure_even_when_tool_exits_zero(self):
        result = subprocess.CompletedProcess([], 0, "", "Skipping /src/a.cc. Compile command not found.\n")
        with unittest.mock.patch.object(ctc, "run_tool", return_value=result):
            output, code = ctc.run_clang_tidy("/src/a.cc", "/build", "/config")
        self.assertEqual(code, 1)
        self.assertIn("Compile command not found", output)

    def test_successful_analysis_is_not_changed(self):
        result = subprocess.CompletedProcess([], 0, "", "")
        with unittest.mock.patch.object(ctc, "run_tool", return_value=result):
            self.assertEqual(ctc.run_clang_tidy("/src/a.cc", "/build", "/config"), ("", 0))

    def test_missing_command_retries_relative_directory_using_temporary_database(self):
        with tempfile.TemporaryDirectory() as root:
            build = os.path.join(root, "build")
            os.mkdir(build)
            compile_dir = os.path.join(root, "relative-build")
            os.mkdir(compile_dir)
            os.mkdir(os.path.join(root, "src"))
            source = os.path.join(root, "src", "a.cc")
            with open(source, "w", encoding="utf-8") as fp:
                fp.write("int value;\n")
            path = os.path.join(build, "compile_commands.json")
            entries = [{"directory": "relative-build", "file": "../src/a.cc", "arguments": ["clang++", "-c", "../src/a.cc"]}]
            with open(path, "w", encoding="utf-8") as fp:
                json.dump(entries, fp)
            calls = []

            def fake_run(cmd, cwd=None):
                calls.append(cmd)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(cmd, 0, "", f"Skipping {source}. Compile command not found.\n")
                retry_dir = cmd[cmd.index("-p") + 1]
                with open(os.path.join(retry_dir, "compile_commands.json"), encoding="utf-8") as fp:
                    retry = json.load(fp)
                self.assertEqual(retry[0]["directory"], compile_dir)
                self.assertEqual(retry[0]["file"], "../src/a.cc")
                self.assertTrue(os.path.isfile(os.path.join(retry[0]["directory"], retry[0]["file"])))
                self.assertEqual(retry[0]["arguments"], entries[0]["arguments"])
                return subprocess.CompletedProcess(cmd, 0, "warning output", "")

            original_cwd = os.getcwd()
            try:
                os.chdir(root)
                with unittest.mock.patch.object(ctc, "run_tool", side_effect=fake_run):
                    self.assertEqual(ctc.run_clang_tidy(source, build, "/config"), ("warning output", 0))
            finally:
                os.chdir(original_cwd)
            self.assertEqual(len(calls), 2)
            self.assertFalse(os.path.exists(calls[1][calls[1].index("-p") + 1]))
            with open(path, encoding="utf-8") as fp:
                self.assertEqual(json.load(fp), entries)

    def test_database_load_error_retries_missing_or_invalid_directories(self):
        errors = (
            (0, 'Error while trying to load a compilation database:\nRunning without flags.\n'),
            (250, 'LLVM ERROR: Cannot chdir into ""!\n'),
            (0, 'Skipping file.cc. Compile command not found.\n'),
            (0, 'json-compilation-database: Missing key: \"directory\"\n'),
            (0, 'Running without flags.\n'),
        )
        with tempfile.TemporaryDirectory() as root:
            for value in (None, "", 42, "missing"):
                entry = {"file": "file.cc", "arguments": ["clang++", "-c", "file.cc"]}
                if value != "missing":
                    entry["directory"] = value
                with open(os.path.join(root, "compile_commands.json"), "w", encoding="utf-8") as fp:
                    json.dump([entry], fp)
                for first_code, first_error in errors:
                    calls = []

                    def fake_run(cmd, cwd=None):
                        calls.append(cmd)
                        if len(calls) == 1:
                            return subprocess.CompletedProcess(cmd, first_code, "", first_error)
                        retry_dir = cmd[cmd.index("-p") + 1]
                        with open(os.path.join(retry_dir, "compile_commands.json"), encoding="utf-8") as fp:
                            repaired = json.load(fp)
                        self.assertEqual(repaired[0]["directory"], ctc.norm_path(root))
                        return subprocess.CompletedProcess(cmd, 0, "analyzed", "")

                    with self.subTest(directory=value, first_code=first_code):
                        with unittest.mock.patch.object(ctc, "run_tool", side_effect=fake_run):
                            self.assertEqual(ctc.run_clang_tidy("file.cc", root, "/config"), ("analyzed", 0))
                        self.assertEqual(len(calls), 2)

    def test_database_load_error_without_safe_retry_is_failure(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "compile_commands.json"), "w", encoding="utf-8") as fp:
                json.dump([{"directory": root, "file": "file.cc"}], fp)
            errors = (
                subprocess.CompletedProcess([], 0, "", "Error while trying to load a compilation database:\n"),
                subprocess.CompletedProcess([], 250, "", 'LLVM ERROR: Cannot chdir into "bad"!\n'),
            )
            for result in errors:
                with self.subTest(returncode=result.returncode):
                    with unittest.mock.patch.object(ctc, "run_tool", return_value=result) as tool:
                        output, code = ctc.run_clang_tidy("file.cc", root, "/config")
                    self.assertNotEqual(code, 0)
                    self.assertEqual(output, result.stderr)
                    self.assertEqual(tool.call_count, 1)
                    with self.assertLogs(ctc.log, level="WARNING") as logs:
                        ctc.log_source_analysis_failure("file.cc", code, output)
                    self.assertIn("compilation database unavailable for file.cc", logs.output[0])
                    self.assertNotIn("exited", logs.output[0])

    def test_retry_does_not_hide_missing_command_or_tool_failure(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "compile_commands.json"), "w", encoding="utf-8") as fp:
                json.dump([{"directory": "relative", "file": "file.cc"}], fp)
            skipped = subprocess.CompletedProcess([], 0, "", "Skipping file.cc. Compile command not found.\n")
            for second, expected in ((skipped, 1), (subprocess.CompletedProcess([], 2, "", "fatal error"), 2)):
                with self.subTest(second=second):
                    with unittest.mock.patch.object(ctc, "run_tool", side_effect=[skipped, second]):
                        _, code = ctc.run_clang_tidy("file.cc", root, "/config")
                    self.assertEqual(code, expected)

    def test_fallback_words_in_source_diagnostics_do_not_block(self):
        message = 'a.cc:1:1: note: Running without flags.\n  puts("Running without flags.");\n'
        result = subprocess.CompletedProcess([], 0, message, "")
        with unittest.mock.patch.object(ctc, "run_tool", return_value=result):
            self.assertEqual(ctc.run_clang_tidy("/src/a.cc", "/build", "/config"), (message, 0))

    def test_retry_cannot_report_success_without_database_flags(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "compile_commands.json"), "w", encoding="utf-8") as fp:
                json.dump([{"directory": "relative", "file": "file.cc"}], fp)
            skipped = subprocess.CompletedProcess([], 0, "", "Skipping file.cc. Compile command not found.\n")
            for message in ('json-compilation-database: Missing key: "directory".\n', "Running without flags.\n"):
                with self.subTest(message=message):
                    fallback = subprocess.CompletedProcess([], 0, "", message)
                    with unittest.mock.patch.object(ctc, "run_tool", side_effect=[skipped, fallback]):
                        self.assertEqual(ctc.run_clang_tidy("file.cc", root, "/config"), (message, 1))




class TestLoadCompileDb(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="clang_tidy_check_cdb_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_missing_file_returns_none(self):
        self.assertIsNone(ctc.load_compile_db(self.tmp))

    def test_main_blocks_empty_database_for_changed_source(self):
        (Path(self.tmp) / "compile_commands.json").write_text("[]", encoding="utf-8")
        old = os.getcwd()
        try:
            with unittest.mock.patch.object(sys, "argv", ["check", "--build-dir", self.tmp]), \
                 unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp), \
                 unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"), \
                 unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="base"), \
                 unittest.mock.patch.object(ctc, "ensure_merge_base", return_value="base"), \
                 unittest.mock.patch.object(ctc, "get_changed_files", return_value=["changed.cc"]), \
                 unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}), \
                 unittest.mock.patch.object(ctc, "run_clang_tidy") as tool:
                self.assertEqual(ctc.main(), 1)
            tool.assert_not_called()
        finally:
            os.chdir(old)

    def test_empty_database_preserves_header_only_analysis(self):
        (Path(self.tmp) / "compile_commands.json").write_text("[]", encoding="utf-8")
        old = os.getcwd()
        try:
            with unittest.mock.patch.object(sys, "argv", ["check", "--build-dir", self.tmp]), \
                 unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp), \
                 unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"), \
                 unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="base"), \
                 unittest.mock.patch.object(ctc, "ensure_merge_base", return_value="base"), \
                 unittest.mock.patch.object(ctc, "get_changed_files", return_value=["changed.h"]), \
                 unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}), \
                 unittest.mock.patch.object(ctc, "run_clang_tidy_standalone", return_value=("", 0)) as tool:
                self.assertEqual(ctc.main(), 0)
            tool.assert_called_once()
        finally:
            os.chdir(old)

    def test_main_rejects_invalid_database_after_source_changes(self):
        path = os.path.join(self.tmp, "compile_commands.json")
        for invalid in ("{", '{"entries": []}', '[{"file": 42}]'):
            with self.subTest(invalid=invalid):
                with open(path, "w", encoding="utf-8") as fp:
                    fp.write(invalid)
                old = os.getcwd()
                try:
                    with unittest.mock.patch.object(sys, "argv", ["check", "--build-dir", self.tmp]):
                        with unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp):
                            with unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"):
                                with unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="base"):
                                    with unittest.mock.patch.object(ctc, "get_changed_files", return_value=["changed.cc"]):
                                        with unittest.mock.patch.object(ctc, "ensure_merge_base", return_value="base"):
                                            self.assertEqual(ctc.main(), 1)
                finally:
                    os.chdir(old)

    def test_main_skips_if_database_not_generated(self):
        old = os.getcwd()
        try:
            with unittest.mock.patch.object(sys, "argv", ["check", "--build-dir", self.tmp]):
                with unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp):
                    with unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"):
                        self.assertEqual(ctc.main(), 0)
        finally:
            os.chdir(old)

    def test_main_detects_warning_relative_to_compile_directory(self):
        compile_dir = os.path.join(self.tmp, "nested")
        os.makedirs(compile_dir)
        with open(os.path.join(self.tmp, "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump([{"directory": compile_dir, "file": "../src/a.cpp"}], fp)
        output = "../src/a.cpp:1:5: warning: too many parameters [readability-function-size]\n"
        old = os.getcwd()
        try:
            with unittest.mock.patch.object(sys, "argv", ["check", "--build-dir", self.tmp]):
                with unittest.mock.patch.object(ctc, "get_repo_root", return_value=self.tmp):
                    with unittest.mock.patch.object(ctc.shutil, "which", return_value="clang-tidy"):
                        with unittest.mock.patch.object(ctc, "resolve_base_ref", return_value="base"):
                            with unittest.mock.patch.object(ctc, "get_changed_files", return_value=["src/a.cpp"]):
                                with unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}):
                                    with unittest.mock.patch.object(ctc, "run_clang_tidy", return_value=(output, 0)):
                                        with unittest.mock.patch.object(ctc, "ensure_merge_base", return_value="base"):
                                            self.assertEqual(ctc.main(), 1)
        finally:
            os.chdir(old)

    def test_malformed_entries_are_rejected(self):
        with open(os.path.join(self.tmp, "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump([{"file": 42}, "not-a-dict", {"file": "valid.cc"}], fp)
        with self.assertRaises(ValueError):
            ctc.load_compile_db(self.tmp)

    def test_non_array_database_is_reported(self):
        with open(os.path.join(self.tmp, "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump({"entries": []}, fp)
        with self.assertRaises(ValueError):
            ctc.load_compile_db(self.tmp)

    def test_relative_entries_resolved_against_build_dir(self):
        # platform-neutral absolute path (Linux: /abs/..., Windows: C:\abs\...)
        abs_file = os.path.join(os.path.abspath(os.sep), "abs", "src", "bar.cc")
        with open(os.path.join(self.tmp, "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump([{"file": "src/foo.cc"}, {"file": abs_file}], fp)
        db = ctc.load_compile_db(self.tmp)
        self.assertEqual(set(db), {
            ctc.norm_path(os.path.join(self.tmp, "src/foo.cc")),
            ctc.norm_path(abs_file),
        })

    def test_empty_directory_falls_back_to_build_dir(self):
        for directory in (None, "", 42):
            with self.subTest(directory=directory):
                with open(os.path.join(self.tmp, "compile_commands.json"), "w", encoding="utf-8") as fp:
                    json.dump([{"directory": directory, "file": "foo.cc"}], fp)
                self.assertEqual(set(ctc.load_compile_db(self.tmp)), {
                    ctc.norm_path(os.path.join(self.tmp, "foo.cc")),
                })

    def test_relative_file_resolved_against_entry_directory(self):
        source_dir = os.path.join(self.tmp, "source")
        with open(os.path.join(self.tmp, "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump([{"directory": source_dir, "file": "foo.cc"}], fp)
        db = ctc.load_compile_db(self.tmp)
        self.assertEqual(set(db), {ctc.norm_path(os.path.join(source_dir, "foo.cc"))})
        self.assertEqual(db[ctc.norm_path(os.path.join(source_dir, "foo.cc"))], [ctc.norm_path(source_dir)])

    def test_relative_directory_resolved_against_process_cwd(self):
        build_dir = os.path.join(self.tmp, "build")
        os.makedirs(build_dir)
        with open(os.path.join(build_dir, "compile_commands.json"), "w", encoding="utf-8") as fp:
            json.dump([{"directory": "relative", "file": "a.cc"}], fp)
        old = os.getcwd()
        try:
            os.chdir(self.tmp)
            db = ctc.load_compile_db(build_dir)
        finally:
            os.chdir(old)
        compile_dir = ctc.norm_path(os.path.join(self.tmp, "relative"))
        source = ctc.norm_path(os.path.join(compile_dir, "a.cc"))
        self.assertEqual(db, {source: [compile_dir]})

    def test_header_with_database_entry_analysis_failure_blocks(self):
        header = os.path.join(self.tmp, "header.h")
        args = ctc.argparse.Namespace(config_file="config", build_dir=self.tmp)
        database = {ctc.norm_path(header): [ctc.norm_path(self.tmp)]}
        with unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}):
            with unittest.mock.patch.object(ctc, "run_clang_tidy", return_value=("error", 1)):
                self.assertEqual(ctc.analyze_files([header], "base", self.tmp, database, args), 1)

    def test_source_without_database_entry_is_exempt_without_invoking_tool(self):
        source = os.path.join(self.tmp, "generated.cc")
        args = ctc.argparse.Namespace(config_file="config", build_dir=self.tmp)
        with unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}):
            with unittest.mock.patch.object(ctc, "run_clang_tidy") as tool:
                self.assertEqual(ctc.analyze_files([source], "base", self.tmp, {}, args), 0)
        tool.assert_not_called()

    def test_header_without_database_entry_analysis_failure_is_warn_only(self):
        args = ctc.argparse.Namespace(config_file="config", build_dir=self.tmp)
        with unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}):
            with unittest.mock.patch.object(ctc, "run_clang_tidy_standalone", return_value=("error", 1)):
                self.assertEqual(ctc.analyze_files(["header.h"], "base", self.tmp, {}, args), 0)




class TestRetryLifetime(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old_cwd = os.getcwd()
        os.chdir(self.root)
        (self.root / "relative-build").mkdir()
        (self.root / "src").mkdir()
        self.sources = []
        entries = []
        for name in ("a.cc", "b.cc"):
            source = self.root / "src" / name
            source.write_text("int value;\n", encoding="utf-8")
            self.sources.append(str(source))
            entries.append({"directory": "relative-build", "file": "../src/" + name,
                            "arguments": ["clang++", "-c", "../src/" + name]})
        self.path = self.root / "compile_commands.json"
        self.path.write_text(json.dumps(entries), encoding="utf-8")
        self.args = ctc.argparse.Namespace(build_dir=str(self.root), config_file="/config")

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.temp.cleanup()

    def run_analysis(self, tool):
        with unittest.mock.patch.object(ctc, "get_added_line_ranges", return_value={1}), \
             unittest.mock.patch.object(ctc, "run_tool", side_effect=tool):
            return ctc.analyze_files(self.sources, "base", str(self.root),
                                     ctc.load_compile_db(str(self.root)), self.args)

    def test_retry_reuses_one_database_and_cleans_it(self):
        retry_dirs = []

        def tool(cmd, cwd=None):
            directory = cmd[cmd.index("-p") + 1]
            if directory == str(self.root):
                return subprocess.CompletedProcess(cmd, 0, "Skipping file.cc. Compile command not found.\n", "")
            retry_dirs.append(directory)
            self.assertTrue(Path(directory, "compile_commands.json").is_file())
            return subprocess.CompletedProcess(cmd, 0, "", "")

        self.assertEqual(self.run_analysis(tool), 0)
        self.assertEqual(len(retry_dirs), 2)
        self.assertEqual(len(set(retry_dirs)), 1)
        self.assertFalse(Path(retry_dirs[0]).exists())

    def test_changed_database_is_not_retried_with_stale_snapshot(self):
        calls = []

        def tool(cmd, cwd=None):
            calls.append(cmd)
            if cmd[cmd.index("-p") + 1] == str(self.root):
                return subprocess.CompletedProcess(cmd, 0, "Skipping file.cc. Compile command not found.\n", "")
            self.path.write_text(self.path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with self.assertLogs(ctc.log, level="WARNING") as logs:
            self.assertEqual(self.run_analysis(tool), 1)
        self.assertEqual(len(calls), 3)
        self.assertIn("changed during analysis", " ".join(logs.output))

    def test_retry_warning_reaches_incremental_violation_gate(self):
        self.sources = self.sources[:1]
        calls = []

        def tool(cmd, cwd=None):
            calls.append(cmd)
            if len(calls) == 1:
                return subprocess.CompletedProcess(cmd, 0, "Skipping file.cc. Compile command not found.\n", "")
            warning = "../src/a.cc:1:5: warning: too many parameters [readability-function-size]\n"
            return subprocess.CompletedProcess(cmd, 0, warning, "")

        with self.assertLogs(ctc.log, level="WARNING") as logs:
            self.assertEqual(self.run_analysis(tool), 1)
        self.assertEqual(len(calls), 2)
        self.assertIn("1 new-code complexity violation", " ".join(logs.output))

    def test_failure_logs_last_three_nonempty_diagnostics(self):
        with self.assertLogs(ctc.log, level="WARNING") as logs:
            ctc.log_source_analysis_failure("a.cc", 2, "old\n\n detail one \ndetail two\ndetail three\n")
        self.assertIn("detail one | detail two | detail three", " ".join(logs.output))
        self.assertNotIn("old", " ".join(logs.output))


if __name__ == "__main__":
    unittest.main()
