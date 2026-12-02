"""Final development run. Predictive tasks finish before fitting count uncertainty."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

from run_development import branch

if __name__ == "__main__":
    provider=sys.argv[1]
    marks=["pass","all"] if provider=="wy" else ["pass"]
    def fold(family,mark):
        branch(family,provider,mark)
        if family=="regular":
            branch("uncertainty",provider,mark)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fold,f,m) for m in marks for f in ["regular","subshift"]]
        for job in as_completed(futures):
            job.result()
