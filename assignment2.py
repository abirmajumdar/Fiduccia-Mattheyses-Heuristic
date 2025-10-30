import numpy as np
import heapq
from collections import defaultdict, deque
import random

class TaskGraphPartitioner:
    def __init__(self, n_tasks, m_processors, execution_times, energy_rates, 
                 comm_energy=None, D=100, max_iterations=100):
        self.n_tasks = n_tasks
        self.m_processors = m_processors
        self.execution_times = execution_times
        self.energy_rates = energy_rates
        self.comm_energy = comm_energy if comm_energy is not None else np.zeros((n_tasks, n_tasks))
        self.D = D
        self.max_iterations = max_iterations
        
        # Initialize partition randomly
        self.partition = np.random.randint(0, m_processors, n_tasks)
        self.best_partition = self.partition.copy()
        self.best_energy = float('inf')
    
    def calculate_aggregate_times(self, partition=None):
        """Calculate aggregate execution times for each processor"""
        if partition is None:
            partition = self.partition
            
        agg_times = np.zeros(self.m_processors)
        for task in range(self.n_tasks):
            processor = partition[task]
            agg_times[processor] += self.execution_times[task][processor]
        return agg_times
    
    def calculate_total_energy(self, partition=None):
        """Calculate total energy consumption including communication"""
        if partition is None:
            partition = self.partition
            
        total_energy = 0
        
        # Execution energy
        for task in range(self.n_tasks):
            processor = partition[task]
            total_energy += self.energy_rates[task][processor] * self.execution_times[task][processor]
        
        # Communication energy (only between dependent tasks on different processors)
        for i in range(self.n_tasks):
            for j in range(i + 1, self.n_tasks):
                if self.comm_energy[i][j] > 0 and partition[i] != partition[j]:
                    total_energy += self.comm_energy[i][j]
        
        return total_energy
    
    def is_load_balanced(self, partition=None):
        """Check if load balancing constraint is satisfied"""
        agg_times = self.calculate_aggregate_times(partition)
        return (np.max(agg_times) - np.min(agg_times)) <= self.D
    
    def calculate_gain(self, task, from_proc, to_proc, current_partition):
        """
        Calculate gain of moving a task from one processor to another
        Gain = reduction in total energy (execution + communication)
        """
        # Create temporary partition for gain calculation
        temp_partition = current_partition.copy()
        temp_partition[task] = to_proc
        
        # Calculate energy before and after move
        current_energy = self.calculate_total_energy(current_partition)
        new_energy = self.calculate_total_energy(temp_partition)
        
        return current_energy - new_energy  # Positive gain means energy reduction
    
    def initialize_buckets(self, partition):
        """Initialize gain buckets for all possible moves"""
        buckets = []
        
        for task in range(self.n_tasks):
            current_proc = partition[task]
            task_gains = []
            
            for target_proc in range(self.m_processors):
                if target_proc != current_proc:
                    gain = self.calculate_gain(task, current_proc, target_proc, partition)
                    # Store as negative for max-heap behavior (we want highest gain first)
                    task_gains.append((-gain, target_proc, task))
            
            if task_gains:
                # Find the best gain for this task
                best_gain, best_target, _ = min(task_gains)
                buckets.append((best_gain, best_target, task, current_proc))
        
        # Convert to max-heap based on gain (using negative gains)
        heapq.heapify(buckets)
        return buckets
    
    def fiduccia_mattheyses_partition(self):
        """Main FM partitioning algorithm"""
        print("Starting Fiduccia-Mattheyses Partitioning...")
        
        for iteration in range(self.max_iterations):
            print(f"\n--- Iteration {iteration + 1} ---")
            
            current_partition = self.partition.copy()
            buckets = self.initialize_buckets(current_partition)
            moved_tasks = set()
            improvement_found = False
            
            iteration_improvement = 0
            
            while buckets and len(moved_tasks) < self.n_tasks // 2:  # Limit moves per iteration
                # Get move with highest gain
                neg_gain, target_proc, task, source_proc = heapq.heappop(buckets)
                gain = -neg_gain
                
                if task in moved_tasks:
                    continue
                
                # Try the move
                temp_partition = current_partition.copy()
                temp_partition[task] = target_proc
                
                # Check constraints
                if self.is_load_balanced(temp_partition):
                    current_energy = self.calculate_total_energy(current_partition)
                    new_energy = self.calculate_total_energy(temp_partition)
                    
                    if new_energy < current_energy:
                        current_partition = temp_partition
                        moved_tasks.add(task)
                        improvement_found = True
                        iteration_improvement += gain
                        
                        print(f"  Moved task T{task+1} from P{source_proc+1} to P{target_proc+1}")
                        print(f"    Gain: {gain:.2f}, New energy: {new_energy:.2f}")
                        
                        # Update buckets for affected tasks (neighbors of moved task)
                        buckets = self.update_buckets_after_move(task, current_partition, moved_tasks)
            
            # Update if improvement found
            if improvement_found:
                self.partition = current_partition
                current_energy = self.calculate_total_energy()
                
                if current_energy < self.best_energy and self.is_load_balanced():
                    self.best_energy = current_energy
                    self.best_partition = current_partition.copy()
                    print(f"  ✅ New best energy: {self.best_energy:.2f} (Improvement: {iteration_improvement:.2f})")
            else:
                print("  No improvement found in this iteration")
                break
        
        return self.best_partition, self.best_energy

    def update_buckets_after_move(self, moved_task, partition, moved_tasks):
        """Update buckets after a task has been moved"""
        buckets = []
        
        # Update gains for all tasks that communicate with the moved task
        affected_tasks = set()
        for task in range(self.n_tasks):
            if self.comm_energy[moved_task][task] > 0:
                affected_tasks.add(task)
        affected_tasks.add(moved_task)  # Also update the moved task itself
        
        for task in affected_tasks:
            if task in moved_tasks:
                continue
                
            current_proc = partition[task]
            task_gains = []
            
            for target_proc in range(self.m_processors):
                if target_proc != current_proc:
                    gain = self.calculate_gain(task, current_proc, target_proc, partition)
                    task_gains.append((-gain, target_proc, task))
            
            if task_gains:
                best_gain, best_target, _ = min(task_gains)
                buckets.append((best_gain, best_target, task, current_proc))
        
        heapq.heapify(buckets)
        return buckets

    def evaluate_partition(self, partition):
        """Evaluate a given partition"""
        agg_times = self.calculate_aggregate_times(partition)
        total_energy = self.calculate_total_energy(partition)
        load_imbalance = np.max(agg_times) - np.min(agg_times)
        is_balanced = load_imbalance <= self.D
        
        print("\n" + "="*60)
        print("PARTITION EVALUATION")
        print("="*60)
        print(f"Total Energy Consumption: {total_energy:.2f}")
        print(f"Load Imbalance: {load_imbalance:.2f}")
        print(f"Load Balance Constraint Satisfied: {is_balanced}")
        print(f"Maximum Allowed Imbalance (D): {self.D}")
        print("\nAggregate Execution Times per Processor:")
        for i, time in enumerate(agg_times):
            print(f"  Processor {i+1}: {time:.2f} ms")
        
        # Calculate energy breakdown
        exec_energy = 0
        comm_energy = 0
        for task in range(self.n_tasks):
            processor = partition[task]
            exec_energy += self.energy_rates[task][processor] * self.execution_times[task][processor]
        
        for i in range(self.n_tasks):
            for j in range(i + 1, self.n_tasks):
                if self.comm_energy[i][j] > 0 and partition[i] != partition[j]:
                    comm_energy += self.comm_energy[i][j]
        
        print(f"\nEnergy Breakdown:")
        print(f"  Execution Energy: {exec_energy:.2f}")
        print(f"  Communication Energy: {comm_energy:.2f}")
        
        return {
            'total_energy': total_energy,
            'load_imbalance': load_imbalance,
            'is_balanced': is_balanced,
            'agg_times': agg_times,
            'exec_energy': exec_energy,
            'comm_energy': comm_energy
        }

    def print_communication_structure(self):
        """Print the communication structure from the PDF graph"""
        print("\n" + "="*50)
        print("COMMUNICATION STRUCTURE (From PDF Graph)")
        print("="*50)
        print("T5 → T2 → T1")
        print("     ↓")
        print("     T3 → T4 → T6")
        print("\nCommunication Energy Values:")
        connections = [
            ("T2", "T1", self.comm_energy[1, 0]),
            ("T5", "T2", self.comm_energy[4, 1]),
            ("T2", "T3", self.comm_energy[1, 2]),
            ("T3", "T4", self.comm_energy[2, 3]),
            ("T4", "T6", self.comm_energy[3, 5])
        ]
        for from_task, to_task, energy in connections:
            print(f"  {from_task} ↔ {to_task}: {energy} energy units")

# Example usage with the actual PDF communication structure
def run_pdf_example():
    # Example data from the assignment
    n_tasks = 6
    m_processors = 3
    D = 100
    
    # Execution times (tasks x processors) - from Table 1
    execution_times = np.array([
        [10, 15, 32],  # T1
        [24, 30, 47],  # T2
        [44, 30, 21],  # T3
        [41, 70, 54],  # T4
        [33, 27, 38],  # T5
        [66, 77, 55]   # T6
    ])
    
    # Energy consumption rates (tasks x processors) - from Table 2
    energy_rates = np.array([
        [8, 5, 6],     # T1
        [4, 3, 7],     # T2
        [6, 7, 9],     # T3
        [4, 7, 5],     # T4
        [4, 5, 8],     # T5
        [6, 9, 10]     # T6
    ])
    
    # Communication energy based on PDF graph structure
    comm_energy = np.zeros((n_tasks, n_tasks))
    
    # Based on the arrows in the PDF diagram:
    comm_energy[1, 0] = 8   # T2 → T1 (this has the "Communication Energy" label)
    comm_energy[4, 1] = 5   # T5 → T2
    comm_energy[1, 2] = 6   # T2 → T3  
    comm_energy[2, 3] = 7   # T3 → T4
    comm_energy[3, 5] = 4   # T4 → T6
    
    # Make it symmetric (if task A communicates with B, then B communicates with A)
    comm_energy[0, 1] = 8   # T1 → T2
    comm_energy[1, 4] = 5   # T2 → T5
    comm_energy[2, 1] = 6   # T3 → T2
    comm_energy[3, 2] = 7   # T4 → T3
    comm_energy[5, 3] = 4   # T6 → T4
    
    # Create partitioner
    partitioner = TaskGraphPartitioner(
        n_tasks=n_tasks,
        m_processors=m_processors,
        execution_times=execution_times,
        energy_rates=energy_rates,
        comm_energy=comm_energy,
        D=D,
        max_iterations=50
    )
    
    # Print communication structure
    partitioner.print_communication_structure()
    
    # Run FM partitioning
    best_partition, best_energy = partitioner.fiduccia_mattheyses_partition()
    
    # Evaluate results
    results = partitioner.evaluate_partition(best_partition)
    
    print("\nFinal Partition:")
    task_assignments = {0: [], 1: [], 2: []}
    for task in range(n_tasks):
        processor = best_partition[task]
        task_assignments[processor].append(f"T{task+1}")
    
    for processor, tasks in task_assignments.items():
        print(f"  Processor {processor+1}: {', '.join(tasks)}")
    
    return best_partition, best_energy, results

# Compare with the example partition from assignment
def compare_with_example():
    print("\n" + "="*60)
    print("COMPARISON WITH EXAMPLE PARTITION FROM ASSIGNMENT")
    print("="*60)
    
    n_tasks = 6
    m_processors = 3
    
    # Same input data
    execution_times = np.array([[10, 15, 32], [24, 30, 47], [44, 30, 21], 
                               [41, 70, 54], [33, 27, 38], [66, 77, 55]])
    energy_rates = np.array([[8, 5, 6], [4, 3, 7], [6, 7, 9], 
                            [4, 7, 5], [4, 5, 8], [6, 9, 10]])
    
    # Communication energy (same as before)
    comm_energy = np.zeros((6, 6))
    comm_energy[1, 0] = comm_energy[0, 1] = 8
    comm_energy[4, 1] = comm_energy[1, 4] = 5
    comm_energy[1, 2] = comm_energy[2, 1] = 6
    comm_energy[2, 3] = comm_energy[3, 2] = 7
    comm_energy[3, 5] = comm_energy[5, 3] = 4
    
    # Example partition from assignment: T1,T2->P1; T3,T4->P2; T5,T6->P3
    example_partition = np.array([0, 0, 1, 1, 2, 2])  # P1=0, P2=1, P3=2
    
    temp_partitioner = TaskGraphPartitioner(n_tasks, m_processors, execution_times, energy_rates, comm_energy)
    
    print("Example partition from assignment (T1,T2→P1; T3,T4→P2; T5,T6→P3):")
    example_eval = temp_partitioner.evaluate_partition(example_partition)
    
    # Get our FM partition
    best_partition, best_energy, our_eval = run_pdf_example()
    
    print(f"\nComparison Results:")
    print(f"Example Partition Energy: {example_eval['total_energy']:.2f}")
    print(f"Our FM Partition Energy: {our_eval['total_energy']:.2f}")
    print(f"Improvement: {example_eval['total_energy'] - our_eval['total_energy']:.2f} "
          f"({((example_eval['total_energy'] - our_eval['total_energy']) / example_eval['total_energy'] * 100):.1f}%)")

if __name__ == "__main__":
    print("TASK GRAPH PARTITIONING USING FIDUCCIA-MATTHEYSES HEURISTIC")
    print("="*60)
    
    # Run with the actual PDF communication structure
    best_partition, best_energy, results = run_pdf_example()
    
    # Compare with the example from assignment
    compare_with_example()