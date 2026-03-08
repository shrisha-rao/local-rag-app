import subprocess
import os
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)


def run_unstructured_ingest(input_path: str,
                            output_dir: str,
                            num_processes: int = 2) -> Tuple[str, str]:
    """Run unstructured-ingest and return (stdout, stderr). Raises on error."""
    command = [
        "unstructured-ingest",
        "local",
        "--input-path",
        input_path,
        "--output-dir",
        output_dir,
        "--num-processes",
        str(num_processes),
        "--recursive",
        "--verbose",
    ]
    process = subprocess.Popen(command,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"Ingest failed: {stderr.decode()}")
    return stdout.decode(), stderr.decode()


def run_unstructured_ingest0(input_path: str,
                             output_dir: str,
                             num_processes: int = 2) -> None:
    """Run unstructured-ingest on local files to produce JSON output."""
    command = [
        "unstructured-ingest",
        "local",
        "--input-path",
        input_path,
        "--output-dir",
        output_dir,
        "--num-processes",
        str(num_processes),
        "--recursive",
        "--verbose",
    ]
    logger.info("Running command: %s", " ".join(command))
    process = subprocess.Popen(command,
                               stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    stdout, stderr = process.communicate()
    if process.returncode == 0:
        logger.info("Unstructured ingest completed successfully.")
        if stdout:
            logger.debug(stdout.decode())
    else:
        logger.error("Unstructured ingest failed: %s", stderr.decode())
        raise RuntimeError("Ingest failed")


def collect_json_files(folder_path: str) -> List[str]:
    """Walk folder and return list of all .json file paths."""
    json_files = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".json"):
                json_files.append(os.path.join(root, file))
    logger.info("Found %d JSON files in %s", len(json_files), folder_path)
    return json_files
