"""Tests never touch the real library: ~/.muser is replaced before any muser module is imported."""
import atexit
import os
import shutil
import tempfile

os.environ["MUSER_HOME"] = tempfile.mkdtemp(prefix="muser-tests-")
atexit.register(shutil.rmtree, os.environ["MUSER_HOME"], ignore_errors=True)
