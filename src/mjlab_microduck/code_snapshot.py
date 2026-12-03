"""Preserve the bytes in experiment Git snapshots, including legacy source encodings."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from git import InvalidGitRepositoryError, NoSuchPathError, Repo
from rsl_rl.utils.logger import Logger


def store_code_state(logger: Logger) -> list[str]:
    if logger.log_dir is None or logger.disable_logs:
        return []

    directory = Path(logger.log_dir) / "git"
    directory.mkdir(parents=True, exist_ok=True)
    snapshots = []
    for origin in logger.git_status_repos:
        try:
            repo = Repo(origin, search_parent_directories=True)
        except (InvalidGitRepositoryError, NoSuchPathError):
            print(f"Could not find git repository in {origin}. Skipping.")
            continue
        with repo:
            if repo.bare or not repo.head.is_valid():
                print(f"No checked-out commit in {origin}. Skipping.")
                continue
            target = directory / f"{Path(repo.working_dir).name}.diff"
            if target.is_file() and target.stat().st_size:
                continue
            commit = repo.head.commit
            options = {"stdout_as_string": False, "strip_newline_in_stdout": False}
            status = repo.git.status(**options)
            diff = repo.git.diff(commit.tree, **options)
            print(f"Storing git diff for '{repo.working_dir}' in: {target}")
            snapshot = NamedTemporaryFile(dir=directory, delete=False)
            temporary = Path(snapshot.name)
            try:
                with snapshot:
                    snapshot.write(f"--- git commit ---\n{commit.hexsha}\n\n\n".encode("ascii"))
                    snapshot.write(b"--- git status ---\n" + status + b"\n\n--- git diff ---\n")
                    snapshot.write(diff)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            snapshots.append(str(target))
    return snapshots
