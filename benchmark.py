#!/usr/bin/env python3
# benchmark.py

import subprocess
import time
import os
import sys
import tempfile
import statistics

def run_command(cmd, timeout=30):
    """运行命令并返回结果"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, 
                              text=True, timeout=timeout)
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Timeout"

def compile_and_run(source_file, branch, runs=5):
    """编译并运行测试，返回平均执行时间和汇编代码行数"""
    print(f"Testing {source_file} on branch {branch}...")
    
    # 切换分支
    subprocess.run(f"git checkout {branch}", shell=True, capture_output=True)
    
    # 编译获取汇编代码
    compile_cmd = f"python3.10 main.py --input {source_file} --riscv"
    ret, asm_output, err = run_command(compile_cmd)
    
    if ret != 0:
        print(f"Compilation failed: {err}")
        return None, None, None
    
    # 统计汇编指令数
    asm_lines = len([line for line in asm_output.split('\n') 
                    if line.strip() and not line.strip().startswith('.') 
                    and not line.strip().endswith(':')])
    
    # 统计move指令数
    move_count = len([line for line in asm_output.split('\n') 
                     if 'mv ' in line or 'move ' in line])
    
    # 创建临时汇编文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.s', delete=False) as f:
        f.write(asm_output)
        asm_file = f.name
    
    try:
        # 汇编和链接
        obj_file = asm_file.replace('.s', '.o')
        exe_file = asm_file.replace('.s', '.exe')
        
        # 使用RISC-V工具链
        assemble_cmd = f"riscv64-unknown-elf-as -march=rv32i -mabi=ilp32 {asm_file} -o {obj_file}"
        link_cmd = f"riscv64-unknown-elf-ld {obj_file} -o {exe_file}"
        
        if run_command(assemble_cmd)[0] != 0:
            print("Assembly failed")
            return None, None, None
            
        if run_command(link_cmd)[0] != 0:
            print("Linking failed")
            return None, None, None
        
        # 多次运行测量时间
        times = []
        for i in range(runs):
            start_time = time.time()
            ret, stdout, stderr = run_command(f"qemu-riscv32 {exe_file}")
            end_time = time.time()
            
            if ret < 0:  # timeout or error
                print(f"Execution failed: {stderr}")
                return None, None, None
                
            times.append(end_time - start_time)
        
        avg_time = statistics.mean(times)
        std_time = statistics.stdev(times) if len(times) > 1 else 0
        
        return avg_time, std_time, asm_lines, move_count
        
    finally:
        # 清理临时文件
        for f in [asm_file, obj_file, exe_file]:
            if os.path.exists(f):
                os.unlink(f)

def main():
    test_cases = [
        "minidecaf-tests/testcases/step13/many_live_vars.c",
        "minidecaf-tests/testcases/step13/many_copies.c", 
        "minidecaf-tests/testcases/step13/complex_control.c",
        "minidecaf-tests/testcases/step13/function_calls.c"
    ]
    
    branches = ["stage-5", "stage-6"]  # brute vs optimized
    results = {}
    
    print("=== Register Allocation Optimization Benchmark ===\n")
    
    for test_case in test_cases:
        if not os.path.exists(test_case):
            print(f"Warning: {test_case} not found, skipping...")
            continue
            
        results[test_case] = {}
        
        for branch in branches:
            result = compile_and_run(test_case, branch)
            if result[0] is not None:
                avg_time, std_time, asm_lines, move_count = result
                results[test_case][branch] = {
                    'time': avg_time,
                    'std': std_time, 
                    'asm_lines': asm_lines,
                    'moves': move_count
                }
            else:
                print(f"Failed to run {test_case} on {branch}")
    
    # 输出结果
    print("\n=== BENCHMARK RESULTS ===\n")
    print(f"{'Test Case':<30} {'Branch':<10} {'Time(s)':<12} {'±Std':<10} {'ASM Lines':<12} {'Move Instr':<12} {'Speedup':<10}")
    print("-" * 100)
    
    for test_case in results:
        if len(results[test_case]) == 2:
            brute_data = results[test_case].get('stage-5')
            opt_data = results[test_case].get('stage-6')
            
            if brute_data and opt_data:
                speedup = brute_data['time'] / opt_data['time']
                asm_reduction = (brute_data['asm_lines'] - opt_data['asm_lines']) / brute_data['asm_lines'] * 100
                move_reduction = (brute_data['moves'] - opt_data['moves']) / max(brute_data['moves'], 1) * 100
                
                test_name = os.path.basename(test_case)
                print(f"{test_name:<30} {'brute':<10} {brute_data['time']:<12.4f} {brute_data['std']:<10.4f} {brute_data['asm_lines']:<12} {brute_data['moves']:<12}")
                print(f"{'':<30} {'optimized':<10} {opt_data['time']:<12.4f} {opt_data['std']:<10.4f} {opt_data['asm_lines']:<12} {opt_data['moves']:<12} {speedup:<10.2f}x")
                print(f"{'':<30} {'improvement':<10} {'':<12} {'':<10} {asm_reduction:<11.1f}% {move_reduction:<11.1f}%")
                print("-" * 100)
    
    # 恢复原分支
    subprocess.run("git checkout stage-6", shell=True, capture_output=True)

if __name__ == "__main__":
    main()