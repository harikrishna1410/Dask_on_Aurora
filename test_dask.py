import os
import time
import subprocess
import argparse
import signal
import sys
import logging
from concurrent.futures import TimeoutError
from dask.distributed import Client, wait, as_completed
import dask
from config_dask import DaskWorkerConfig, launch_scheduler, get_scheduler_file

# Setup logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/main.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_serial_example(task_id, sleep_time, task_type="cpu"):
    """Execute the serial example task"""
    result = subprocess.run(
        ['/lus/flare/projects/datascience/hari/task_launch_scaling/pattern1/dask/serial_example', 
         str(sleep_time), 'false'],
        capture_output=True,
        text=True
    )
    return f"task {task_id} ({task_type}): {result.returncode}"


def arg_parse():
    parser = argparse.ArgumentParser()    
    parser.add_argument('--sleep-time', type=int, default=10,
                        help='sleep time for tasks in seconds')
    parser.add_argument('--num-tasks-per-worker', type=int, default=10,
                        help='number of tasks per worker')
    parser.add_argument('--concurrent-workers', type=int, default=12,
                        help='number of concurrent workers')
    parser.add_argument('--io-type', type=str, default='per-node',
                        help='file output strategy for task stdout/err')
    parser.add_argument('--scheduler-mode', type=str, default='manual',
                        choices=['manual', 'mpi'],
                        help='how to launch scheduler and workers (manual or mpi)')
    
    return parser.parse_args()


def get_output_files(io_type, task_id, n_nodes, cwd, task_type="cpu"):
    """Determine stdout and stderr file paths based on io_type"""
    if io_type == 'by-node':
        stdout = f"{cwd}/output-by-node/{task_id%n_nodes}/hello_affinity_{task_type}_{task_id%n_nodes}.out"
        stderr = f"{cwd}/output-by-node/{task_id%n_nodes}/hello_affinity_{task_type}_{task_id%n_nodes}.err"
    elif io_type == 'by-task':
        stdout = f"{cwd}/output-by-task/{task_id}/hello_affinity_{task_type}_{task_id}.out"
        stderr = f"{cwd}/output-by-task/{task_id}/hello_affinity_{task_type}_{task_id}.err"
    else:
        stdout = stderr = '/dev/null'
    
    return stdout, stderr


def wait_for_tasks(futures, task_type, zero_latency_runtime, timeout_multiplier=10):
    """Wait for all tasks to finish and return completion statistics"""
    n_tasks = len(futures)
    logger.info(f"Waiting for {n_tasks} {task_type} tasks to finish")
    
    start_time = time.perf_counter()
    n_finished = 0
    
    timeout = zero_latency_runtime * timeout_multiplier
    
    # Wait for all futures with timeout
    try:
        wait(futures, timeout=timeout)
        n_finished = sum(1 for f in futures if f.done())
    except TimeoutError:
        logger.warning(f"Some {task_type} tasks timed out")
        n_finished = sum(1 for f in futures if f.done())
    
    end_time = time.perf_counter()
    runtime = end_time - start_time
    
    return n_finished, runtime


def run_tasks_no_wait(client, task_type, n_tasks_per_worker, sleep_time, 
                      n_workers_per_node, io_type, worker_resources=None):
    """Submit tasks without waiting for completion"""
    
    # Get the number of nodes from the PBS_NODEFILE environment variable
    nodefile = os.getenv("PBS_NODEFILE")
    n_nodes = len(open(nodefile).readlines())
    cwd = os.getcwd()
    
    # Set the number of tasks to run
    n_tasks = n_tasks_per_worker * n_workers_per_node * n_nodes
    logger.info(f"Running {n_tasks} {task_type} tasks on {n_nodes} nodes")
    
    # Submit the tasks
    futures = []
    for i in range(n_tasks):
        stdout, stderr = get_output_files(io_type, i, n_nodes, cwd, task_type.lower())
        
        # Submit task with resource specification if provided
        if worker_resources:
            future = client.submit(
                run_serial_example, 
                i, 
                sleep_time, 
                task_type,
                resources=worker_resources,
                pure=False
            )
        else:
            future = client.submit(
                run_serial_example, 
                i, 
                sleep_time, 
                task_type,
                pure=False
            )
        futures.append(future)
    
    return futures


def run_tasks(client, config_name, task_type, n_tasks_per_worker, sleep_time, 
              n_workers_per_node, io_type, worker_resources=None):
    """Run tasks with the given configuration and parameters"""
    
    logger.info(f"Hello Dask ({config_name})")
    
    zero_latency_runtime = sleep_time * n_tasks_per_worker
    
    futures = run_tasks_no_wait(
        client, task_type, n_tasks_per_worker, sleep_time, 
        n_workers_per_node, io_type, worker_resources
    )
    
    # Get the number of nodes from the PBS_NODEFILE environment variable
    nodefile = os.getenv("PBS_NODEFILE")
    n_nodes = len(open(nodefile).readlines())
    n_tasks = n_tasks_per_worker * n_workers_per_node * n_nodes
    
    # Wait for all tasks to finish
    n_finished, runtime = wait_for_tasks(futures, task_type, zero_latency_runtime)
    
    if n_finished == n_tasks:
        logger.info(f"All {task_type} tasks finished in {runtime:.2f} seconds")
        logger.info(f"{task_type} Tasks per second per node: {n_tasks/runtime/n_nodes:.2f}")
        logger.info(f"{task_type} Runtime - Zero latency runtime: {runtime - zero_latency_runtime:.2f} seconds")
    else:
        logger.warning(f"Not all {task_type} tasks finished, only {n_finished} out of {n_tasks} tasks")
        logger.info(f"{task_type} Runtime is {runtime:.2f} seconds")


def launch_workers_with_config(config_dict, interface='bond0'):
    """Launch Dask workers based on configuration dictionary"""
    scheduler_file = get_scheduler_file()
    num_nodes = int(os.popen(f"wc -l < {os.getenv('PBS_NODEFILE')}").read().strip())
    worker_procs = []
    
    for worker_type, worker_opts in config_dict.items():
        n_workers = worker_opts['nworkers']
        nthreads = worker_opts.get('nthreads', 1)
        resources = worker_opts.get('resources', {})
        cpu_affinity = worker_opts.get('cpu_affinity', 'list:0')
        
        # Build CPU affinity string - convert from "list:1:2:3" to "1,2,3" for MPI
        if cpu_affinity.startswith('list:'):
            affinity_list = cpu_affinity[5:].replace(':', ',')
        else:
            affinity_list = '0'
        
        ppn = n_workers // num_nodes
        
        # Build resource string for dask-worker
        resource_str = ','.join([f"{k}={v}" for k, v in resources.items()])
        
        logger.info(f"Launching {n_workers} {worker_type} workers ({ppn} per node)")
        
        cmd = [
            'mpiexec',
            '-n', str(n_workers),
            '--ppn', str(ppn),
            '--cpu-bind', f'list:{affinity_list}',
            'dask-worker',
            f'--scheduler-file={scheduler_file}',
            f'--interface={interface}',
            f'--nthreads={nthreads}',
            '--no-dashboard',
        ]
        
        if resource_str:
            cmd.extend(['--resources', resource_str])
        
        logger.info(f"Worker command: {' '.join(cmd)}")
        
        # Launch workers and redirect output to log files for debugging
        worker_stdout = open(f'logs/worker_{worker_type}_stdout.log', 'w')
        worker_stderr = open(f'logs/worker_{worker_type}_stderr.log', 'w')
        proc = subprocess.Popen(cmd, stdout=worker_stdout, stderr=worker_stderr)
        worker_procs.append((proc, worker_stdout, worker_stderr))
    
    return worker_procs


def cleanup_workers(worker_procs, scheduler_proc):
    """Clean up worker and scheduler processes"""
    logger.info("Cleaning up workers and scheduler...")
    for item in worker_procs:
        if isinstance(item, tuple):
            proc, stdout, stderr = item
            stdout.close()
            stderr.close()
        else:
            proc = item
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    
    if scheduler_proc:
        scheduler_proc.terminate()
        try:
            scheduler_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            scheduler_proc.kill()


def main():
    args = arg_parse()
    for arg_name, arg_value in vars(args).items():
        logger.info(f"Argument '{arg_name}': {arg_value}")
    
    scheduler_proc = None
    worker_procs = []
    
    # Setup signal handler for cleanup
    def signal_handler(sig, frame):
        cleanup_workers(worker_procs, scheduler_proc)
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    if args.scheduler_mode == 'mpi':
        # Use dask-mpi for initialization
        from dask_mpi import initialize
        logger.info("Initializing Dask with MPI")
        initialize(interface='bond0')
        client = Client()
    else:
        # Manual mode: launch scheduler and workers with proper configuration
        logger.info("Launching Dask scheduler and workers manually")
        
        # Get worker configuration
        worker_config = DaskWorkerConfig()
        
        # Select configuration based on concurrent workers
        if args.concurrent_workers == 12:
            config_dict = worker_config.get_single_tile_config()
            config_name = "tile config"
        elif args.concurrent_workers == 24:
            config_dict = worker_config.get_two_ccs_config()
            config_name = "2 ccs config"
        elif args.concurrent_workers == 48:
            config_dict = worker_config.get_four_ccs_config()
            config_name = "4 ccs config"
        elif args.concurrent_workers == 102:
            config_dict = worker_config.get_single_core_tile_config()
            config_name = "full node config"
        else:
            raise ValueError(f"Unsupported number of concurrent workers: {args.concurrent_workers}")
        
        logger.info(f"Using {config_name}")
        
        # Launch scheduler
        scheduler_proc = launch_scheduler(interface='bond0')
        
        # Connect to scheduler
        scheduler_file = get_scheduler_file()
        client = Client(scheduler_file=scheduler_file, timeout='60s')
        logger.info(f"Connected to scheduler")
        
        # Launch workers with configuration
        worker_procs = launch_workers_with_config(config_dict, interface='bond0')
    
    logger.info(f"Dask client: {client}")
    logger.info(f"Dashboard link: {client.dashboard_link}")
    
    # Calculate expected number of workers
    nodefile = os.getenv("PBS_NODEFILE")
    n_nodes = len(open(nodefile).readlines())
    expected_workers = args.concurrent_workers * n_nodes
    
    # Wait for all workers to connect with retry logic that polls gradually
    logger.info(f"Waiting for {expected_workers} workers to connect...")
    
    # Use Dask's built-in wait_for_workers
    initial_workers = len(client.scheduler_info(n_workers=-1)['workers'])
    logger.info(f"Initial workers connected: {initial_workers}")
    
    try:
        client.wait_for_workers(n_workers=expected_workers, timeout=600)
        logger.info(f"wait_for_workers completed successfully")
    except TimeoutError as e:
        current_workers = len(client.scheduler_info(n_workers=-1)['workers'])
        logger.warning(f"TimeoutError: Only {current_workers}/{expected_workers} workers connected: {e}")
        cleanup_workers(worker_procs, scheduler_proc)
        sys.exit(1)
    except Exception as e:
        current_workers = len(client.scheduler_info(n_workers=-1)['workers'])
        logger.warning(f"Exception during wait_for_workers: {e} (type: {type(e).__name__})")
        logger.warning(f"Current workers: {current_workers}/{expected_workers}")
        cleanup_workers(worker_procs, scheduler_proc)
        sys.exit(1)
    
    # Get worker info and verify count
    worker_info = client.scheduler_info(n_workers=-1)['workers']
    actual_workers = len(worker_info)
    logger.info(f"Number of workers connected: {actual_workers}/{expected_workers}")
    
    if actual_workers != expected_workers:
        logger.error(f"Worker count mismatch! Expected {expected_workers}, got {actual_workers}")
        logger.info("Connected worker details:")
        for worker_id, worker_data in worker_info.items():
            logger.info(f"  Worker {worker_id}: {worker_data.get('host', 'unknown')} - resources: {worker_data.get('resources', {})}")
        
        logger.info(f"\nCheck logs/worker_*_stderr.log for worker startup errors")
        
        cleanup_workers(worker_procs, scheduler_proc)
        sys.exit(1)
    
    logger.info(f"All {expected_workers} workers connected successfully")
    
    # Get the number of nodes
    nodefile = os.getenv("PBS_NODEFILE")
    n_nodes = len(open(nodefile).readlines())
    
    if args.concurrent_workers == 12:
        # Single tile config (12 GPU workers per node)
        run_tasks(client, "tile config", "GPU", 
                  args.num_tasks_per_worker, args.sleep_time, 12, args.io_type,
                  worker_resources={'gpu': 1})
    
    elif args.concurrent_workers == 24:
        # Two CCs config (24 workers per node)
        run_tasks(client, "2 ccs config", "GPU", 
                  args.num_tasks_per_worker, args.sleep_time, 24, args.io_type,
                  worker_resources={'gpu': 1})
    
    elif args.concurrent_workers == 48:
        # Four CCs config (48 workers per node)
        run_tasks(client, "4 ccs config", "GPU", 
                  args.num_tasks_per_worker, args.sleep_time, 48, args.io_type,
                  worker_resources={'gpu': 1})
    
    elif args.concurrent_workers == 102:
        # Full node config (90 CPU + 12 GPU workers per node)
        n_tasks = args.num_tasks_per_worker * (90 + 12) * n_nodes
        
        cpu_futures = run_tasks_no_wait(
            client, "CPU", args.num_tasks_per_worker, args.sleep_time, 90, 
            args.io_type, worker_resources={'cpu': 1}
        )
        
        gpu_futures = run_tasks_no_wait(
            client, "GPU", args.num_tasks_per_worker, args.sleep_time, 12, 
            args.io_type, worker_resources={'gpu': 1}
        )
        
        # Wait for all tasks to finish
        zero_latency_runtime = args.num_tasks_per_worker * args.sleep_time
        n_finished, runtime = wait_for_tasks(
            cpu_futures + gpu_futures, "CPU+GPU", zero_latency_runtime
        )
        
        if n_finished == n_tasks:
            logger.info(f"All CPU+GPU tasks finished in {runtime:.2f} seconds")
            logger.info(f"CPU+GPU Tasks per second per node: {n_tasks/runtime/n_nodes:.2f}")
            logger.info(f"CPU+GPU Runtime - Zero latency runtime: {runtime - zero_latency_runtime:.2f} seconds")
        else:
            logger.warning(f"Not all CPU+GPU tasks finished, only {n_finished} out of {n_tasks} tasks")
            logger.info(f"CPU+GPU Runtime is {runtime:.2f} seconds")
    
    else:
        raise ValueError(f"Unsupported number of concurrent workers: {args.concurrent_workers}")
    
    logger.info("Goodbye Dask")
    client.close()
    
    # Cleanup if we launched manually
    if args.scheduler_mode == 'manual':
        cleanup_workers(worker_procs, scheduler_proc)


if __name__ == "__main__":
    main()
