"""
Configuration helpers for setting up Dask distributed workers on Aurora HPC system.

This module provides utilities to launch Dask workers with proper CPU affinity
and GPU resource configuration for different execution patterns.
"""

import os
import sys
import subprocess
from typing import List, Dict, Optional


def get_num_nodes() -> int:
    """Get the number of nodes from PBS_NODEFILE."""
    node_file = os.getenv("PBS_NODEFILE")
    with open(node_file, "r") as f:
        node_list = f.readlines()
        return len(node_list)


def get_node_list() -> List[str]:
    """Get the list of node hostnames from PBS_NODEFILE."""
    node_file = os.getenv("PBS_NODEFILE")
    with open(node_file, "r") as f:
        return [line.strip() for line in f.readlines()]


def get_scheduler_file() -> str:
    """Get path to scheduler file."""
    return os.path.join(os.getcwd(), "scheduler.json")


def get_worker_options(
    worker_type: str,
    n_workers: int,
    cpu_affinity: Optional[str] = None,
    gpu_list: Optional[List[int]] = None,
    memory_limit: str = "auto",
    nthreads: int = 1
) -> Dict:
    """
    Generate worker configuration options.
    
    Args:
        worker_type: Type of worker ("cpu" or "gpu")
        n_workers: Number of workers
        cpu_affinity: CPU affinity string (e.g., "list:1:2:3")
        gpu_list: List of GPU indices to assign to workers
        memory_limit: Memory limit per worker
        nthreads: Number of threads per worker
    
    Returns:
        Dictionary of worker options
    """
    options = {
        "nworkers": n_workers,
        "nthreads": nthreads,
        "memory_limit": memory_limit,
        "name": worker_type,
    }
    
    if cpu_affinity:
        options["cpu_affinity"] = cpu_affinity
    
    if gpu_list:
        options["resources"] = {"gpu": 1}
        options["gpu_list"] = gpu_list
    else:
        options["resources"] = {"cpu": 1}
    
    return options


class DaskWorkerConfig:
    """Configuration class for Dask workers on Aurora."""
    
    def __init__(self):
        self.num_nodes = get_num_nodes()
        self.node_list = get_node_list()
        
        # Aurora CPU configuration
        self.all_cores = [f"{i}" for i in range(104)]
        self.all_cores.remove("52")  # Remove core 52
        self.all_cores.remove("0")   # Remove core 0
        
        # Start cores for GPU tiles
        self.start_cores = [1, 9, 17, 25, 33, 41, 53, 61, 69, 77, 85, 93]
    
    def get_single_core_tile_config(self) -> Dict:
        """
        Configuration for 102 CPU workers + 12 GPU workers per node.
        Each worker uses a single core/tile.
        """
        cpu_affinity_cpu = "list:" + ":".join(self.all_cores)
        cpu_affinity_gpu = "list:" + ":".join([f"{st}-{st+7}" for st in self.start_cores])
        
        return {
            "cpu": get_worker_options(
                worker_type="cpu",
                n_workers=102 * self.num_nodes,
                cpu_affinity=cpu_affinity_cpu,
            ),
            "gpu": get_worker_options(
                worker_type="gpu",
                n_workers=12 * self.num_nodes,
                cpu_affinity=cpu_affinity_gpu,
                gpu_list=[i for i in range(12)],
            ),
        }
    
    def get_single_core_config(self) -> Dict:
        """
        Configuration for 102 CPU workers per node only.
        """
        cpu_affinity = "list:" + ":".join(self.all_cores)
        
        return {
            "cpu": get_worker_options(
                worker_type="cpu",
                n_workers=102 * self.num_nodes,
                cpu_affinity=cpu_affinity,
            ),
        }
    
    def get_single_tile_config(self) -> Dict:
        """
        Configuration for 12 GPU workers per node (1 worker per tile).
        """
        cpu_affinity = "list:" + ":".join([f"{st}-{st+7}" for st in self.start_cores])
        
        return {
            "gpu": get_worker_options(
                worker_type="gpu",
                n_workers=12 * self.num_nodes,
                cpu_affinity=cpu_affinity,
                gpu_list=[i for i in range(12)],
            ),
        }
    
    def get_two_ccs_config(self) -> Dict:
        """
        Configuration for 24 GPU workers per node (2 workers per tile).
        """
        cpu_affinity = "list:" + ":".join([f"{st}-{st+3}:{st+4}-{st+7}" for st in self.start_cores])
        gpu_list = [i for i in range(12) for _ in range(2)]
        
        return {
            "gpu": get_worker_options(
                worker_type="gpu",
                n_workers=24 * self.num_nodes,
                cpu_affinity=cpu_affinity,
                gpu_list=gpu_list,
            ),
        }
    
    def get_four_ccs_config(self) -> Dict:
        """
        Configuration for 48 GPU workers per node (4 workers per tile).
        """
        cpu_affinity = "list:" + ":".join(
            [f"{st}-{st+1}:{st+2}-{st+3}:{st+4}-{st+5}:{st+6}-{st+7}" for st in self.start_cores]
        )
        gpu_list = [i for i in range(12) for _ in range(4)]
        
        return {
            "gpu": get_worker_options(
                worker_type="gpu",
                n_workers=48 * self.num_nodes,
                cpu_affinity=cpu_affinity,
                gpu_list=gpu_list,
            ),
        }


def launch_scheduler(interface: str = "bond0", port: int = 8786) -> subprocess.Popen:
    """
    Launch a Dask scheduler.
    
    Args:
        interface: Network interface to bind to
        port: Port number for scheduler
    
    Returns:
        Popen object for the scheduler process
    """
    scheduler_file = get_scheduler_file()
    cmd = [
        "dask-scheduler",
        f"--interface={interface}",
        f"--port={port}",
        f"--scheduler-file={scheduler_file}",
    ]
    
    # Remove scheduler file if it exists
    if os.path.exists(scheduler_file):
        os.remove(scheduler_file)
    
    print(f"Launching scheduler: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd)
    
    # Wait for scheduler file to be created
    import time
    max_wait = 30
    waited = 0
    while not os.path.exists(scheduler_file) and waited < max_wait:
        time.sleep(0.5)
        waited += 0.5
    
    if not os.path.exists(scheduler_file):
        raise RuntimeError(f"Scheduler file not created after {max_wait} seconds")
    
    print(f"Scheduler file created: {scheduler_file}", flush=True)
    return proc


def launch_workers_mpi(
    n_workers_per_node: int,
    interface: str = "bond0",
    cpu_affinity: Optional[str] = None,
    resources: Optional[Dict] = None,
    nthreads: int = 1,
) -> subprocess.Popen:
    """
    Launch Dask workers using MPI.
    
    Args:
        n_workers_per_node: Number of workers per node
        interface: Network interface to bind to
        cpu_affinity: CPU affinity specification
        resources: Resource specification for workers
        nthreads: Number of threads per worker
    
    Returns:
        Popen object for the worker processes
    """
    scheduler_file = get_scheduler_file()
    num_nodes = get_num_nodes()
    total_workers = n_workers_per_node * num_nodes
    
    cmd = [
        "mpiexec",
        "-n", str(total_workers),
        "--ppn", str(n_workers_per_node),
        "--cpu-bind", "list:1" if cpu_affinity is None else cpu_affinity,
        "dask-worker",
        f"--scheduler-file={scheduler_file}",
        f"--interface={interface}",
        f"--nthreads={nthreads}",
        "--no-dashboard",
    ]
    
    if resources:
        for key, value in resources.items():
            cmd.extend([f"--resources", f"{key}={value}"])
    
    print(f"Launching workers: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd)
    
    return proc
