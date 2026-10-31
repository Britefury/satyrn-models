"""Run Python code in a gVisor-sandboxed Docker container."""

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

from satyrn.dataset.utils.container import (
    SANDBOX_LABEL_NAME,
    DockerContainer,
    build_docker_image,
    docker_available,
    gvisor_available,
    remove_leftover_containers,
)

logger = logging.getLogger(__name__)

MAX_OUTPUT_CHARACTERS = 12000
TIMEOUT_SECONDS = 20
SANDBOX_DOCKERFILE = Path(__file__).with_name("sandbox.dockerfile")


def get_predecessor_python_version(python_version: str) -> str:
    """Return the Python feature release immediately before python_version."""
    major, minor, *_ = python_version.split(".")
    # The .0 release, which has none of the changes backported to later patch releases
    predecessor_version = f"{major}.{int(minor) - 1}.0"
    return predecessor_version


def truncate(text: str, limit: int = MAX_OUTPUT_CHARACTERS) -> str:
    """Return text cut to limit characters, noting how many were cut."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated, {len(text) - limit} more characters]"


def build_sandbox_image(python_version: str) -> str:
    """Build and return the project sandbox image for python_version if needed."""
    return build_docker_image(f"{SANDBOX_LABEL_NAME}:{python_version}", SANDBOX_DOCKERFILE, python_version)


@dataclass
class RunResult:
    """The outcome of running code in a sandbox. exit_code is None if the run timed out."""

    output: str
    exit_code: int | None
    timed_out: bool


class Sandbox:
    """A Docker container that runs Python code under a fixed Python version."""

    def __init__(self, python_version: str) -> None:
        if not docker_available():
            raise RuntimeError("Docker is not available.")

        self.python_version = python_version
        self.image = build_sandbox_image(python_version)
        self.use_gvisor = gvisor_available()
        if not self.use_gvisor:
            logger.warning("gVisor (runsc) is not registered with Docker; running without sandbox isolation.")

    def run(self, code: str) -> str:
        """Run code in the container. Return its combined output."""
        return self.execute(code).output

    def execute(self, code: str) -> RunResult:
        """Run code in the container. Return its combined output and how it ended."""
        container = DockerContainer(
            self.image,
            workdir="/tmp",
            gvisor=self.use_gvisor,
            extra_args=[
                "--network=none",
                "--cap-drop=ALL",
                "-u",
                "65534:65534",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,nosuid,nodev",
            ],
        )
        try:
            result = container.run(["python3", "-u", "-c", code], timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return RunResult(f"[did not terminate within {TIMEOUT_SECONDS} seconds]", exit_code=None, timed_out=True)
        return RunResult(truncate(result.stdout), exit_code=result.returncode, timed_out=False)
