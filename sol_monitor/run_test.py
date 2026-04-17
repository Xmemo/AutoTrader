#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import asyncio
import logging

# 设置路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.login import setup_logger

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='SOL监控测试工具')
    
    # 测试类型
    parser.add_argument('--test', '-t', type=str, required=False, 
                        choices=['session', 'performance', 'continuous', 'all'],
                        default='all',
                        help='要运行的测试类型: session(会话持久性), performance(性能), continuous(持续监控), all(所有)')
    
    # 持续测试的时间
    parser.add_argument('--duration', '-d', type=int, required=False, 
                        default=3600, 
                        help='持续测试的时间(秒)，默认3600秒(1小时)')
    
    # 会话名称
    parser.add_argument('--session', '-s', type=str, required=False, 
                        default='test_session', 
                        help='测试使用的会话名称，默认为test_session')
    
    # 日志级别
    parser.add_argument('--log-level', '-l', type=str, 
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        default='INFO',
                        help='日志级别，默认为INFO')
    
    return parser.parse_args()

async def run_session_test():
    """运行会话持久性测试"""
    print("运行会话持久性测试...")
    from tests.test_monitor_performance import TestSessionPersistence
    
    test = TestSessionPersistence()
    test.setUp()
    await test.test_session_persistence()
    
    print("会话持久性测试完成")

async def run_performance_test():
    """运行监控性能测试"""
    print("运行监控性能测试...")
    from tests.test_monitor_performance import TestMonitorPerformance
    
    test = TestMonitorPerformance()
    test.setUp()
    await test.test_reconnection()
    await test.test_idle_detection()
    await test.test_message_handling()
    await test.test_long_running_monitoring()
    
    print("监控性能测试完成")

def run_continuous_test(duration=3600, session_name='continuous_test'):
    """运行持续监控测试"""
    print(f"运行持续监控测试，时长 {duration} 秒...")
    
    # 设置环境变量
    os.environ['TEST_DURATION'] = str(duration)
    
    # 导入并运行测试
    from tests.test_continuous_monitoring import run_test
    run_test()
    
    print("持续监控测试完成")

async def main():
    """主函数"""
    args = parse_args()
    
    # 设置日志级别
    log_level = getattr(logging, args.log_level)
    logger = setup_logger(log_level)
    
    # 设置环境变量
    os.environ['TEST_DURATION'] = str(args.duration)
    
    # 根据测试类型运行不同的测试
    if args.test == 'session' or args.test == 'all':
        await run_session_test()
    
    if args.test == 'performance' or args.test == 'all':
        await run_performance_test()
    
    if args.test == 'continuous' or args.test == 'all':
        # 持续测试需要单独运行，不能和其他测试一起
        if args.test == 'continuous':
            run_continuous_test(args.duration, args.session)
        else:
            print("提示: 要运行长时间的持续监控测试，请使用 --test continuous 参数")

if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n测试被用户中断")
    except Exception as e:
        print(f"运行测试时发生错误: {str(e)}")
        sys.exit(1) 