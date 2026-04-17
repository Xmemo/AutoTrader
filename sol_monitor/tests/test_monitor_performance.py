import asyncio
import logging
import os
import sys
import unittest
import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from modules.login import telegram_login
from modules.channel_monitor import ChannelMonitor

# 设置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('test_monitor')

class TestSessionPersistence(unittest.TestCase):
    """测试会话持久性"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 确保会话目录存在
        os.makedirs('sessions', exist_ok=True)
        
        # 测试配置
        self.api_id = int(os.environ.get("TG_API_ID", "0"))
        self.api_hash = os.environ.get("TG_API_HASH", "")
        self.phone = os.environ.get("TG_PHONE", "")
        self.session_name = 'test_session'
        self.proxy = ('socks5', os.environ.get("TG_PROXY_HOST", "127.0.0.1"), int(os.environ.get("TG_PROXY_PORT", "7890")))
        
        # 会话文件路径
        self.string_session_path = f"sessions/{self.session_name}_string.txt"
        if not self.api_id or not self.api_hash or not self.phone:
            self.skipTest("未设置 TG_API_ID/TG_API_HASH/TG_PHONE")
    
    async def test_session_persistence(self):
        """测试会话持久性 - 创建会话字符串并验证再次登录时不需要验证码"""
        # 删除已有的会话文件（如果存在）
        if os.path.exists(self.string_session_path):
            logger.info(f"删除现有会话文件: {self.string_session_path}")
            os.remove(self.string_session_path)
        
        # 第一次登录 - 可能需要验证码
        logger.info("第一次登录 - 可能需要输入验证码")
        client1 = await telegram_login(
            self.api_id, 
            self.api_hash, 
            self.phone, 
            self.session_name,
            self.proxy
        )
        
        # 验证会话字符串文件是否已创建
        self.assertTrue(os.path.exists(self.string_session_path), 
                        "会话字符串文件应该已创建")
        
        # 断开连接
        await client1.disconnect()
        logger.info("第一次客户端已断开连接")
        
        # 第二次登录 - 应使用会话字符串且不需要验证码
        logger.info("第二次登录 - 应使用会话字符串且不需要验证码")
        start_time = time.time()
        client2 = await telegram_login(
            self.api_id, 
            self.api_hash, 
            self.phone, 
            self.session_name,
            self.proxy
        )
        login_time = time.time() - start_time
        
        # 验证登录是否快速完成（使用会话字符串应该很快）
        logger.info(f"第二次登录耗时: {login_time:.2f}秒")
        self.assertLess(login_time, 3.0, "使用会话字符串的登录应该很快完成")
        
        # 验证客户端是否已授权
        self.assertTrue(await client2.is_user_authorized(), 
                        "客户端应该已授权")
        
        # 断开连接
        await client2.disconnect()
        logger.info("第二次客户端已断开连接")

class TestMonitorPerformance(unittest.TestCase):
    """测试监控性能"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 创建模拟客户端
        self.client = MagicMock()
        self.client.is_connected.return_value = True
        self.client.is_user_authorized.return_value = asyncio.Future()
        self.client.is_user_authorized.return_value.set_result(True)
        self.client.get_me.return_value = asyncio.Future()
        self.client.get_me.return_value.set_result(MagicMock(first_name="TestUser"))
        
        # 创建监控器
        self.monitor = ChannelMonitor(self.client, "test_bot")
        self.monitor.add_channel(123456789)  # 添加测试频道
    
    async def test_reconnection(self):
        """测试断线重连功能"""
        # 模拟连接断开
        self.client.is_connected.return_value = False
        
        # 调用重连方法
        await self.monitor.reconnect()
        
        # 验证是否尝试重新连接
        self.client.connect.assert_called_once()
    
    async def test_idle_detection(self):
        """测试空闲检测功能"""
        # 设置初始消息时间为很久以前
        self.monitor.last_message_time = datetime.now() - timedelta(seconds=600)
        
        # 设置较短的检测间隔和空闲时间，方便测试
        self.monitor.connection_check_interval = 1
        self.monitor.max_idle_time = 10
        
        # 启动空闲检测任务
        task = asyncio.create_task(self.monitor.connection_check_loop())
        
        # 等待足够的时间让检测运行
        await asyncio.sleep(2)
        
        # 取消任务
        task.cancel()
        
        # 验证是否尝试获取用户信息（检测连接）
        self.client.get_me.assert_called()
    
    async def test_message_handling(self):
        """测试消息处理功能"""
        # 模拟消息事件
        event = MagicMock()
        event.chat_id = 123456789
        event.message.id = 1
        
        # 使用补丁模拟处理消息函数，以避免实际网络调用
        with patch('modules.message_handler.process_message') as mock_process:
            # 设置模拟返回值
            mock_process.return_value = asyncio.Future()
            mock_process.return_value.set_result(True)
            
            # 调用消息处理方法
            await self.monitor.handle_new_message(event)
            
            # 验证消息是否被处理
            mock_process.assert_called_once_with(event, self.client, "test_bot")
            
            # 验证统计信息是否更新
            self.assertEqual(self.monitor.stats['total_messages'], 1)
            self.assertEqual(self.monitor.stats['filtered_messages'], 1)
            self.assertEqual(self.monitor.stats['processed_contracts'], 1)
    
    async def test_long_running_monitoring(self):
        """测试长时间运行的监控性能
        
        这个测试会启动监控并运行一段时间（默认30秒），然后检查监控器状态。
        可以通过设置环境变量 TEST_DURATION 来调整测试时间（单位：秒）。
        """
        # 从环境变量获取测试时间（默认30秒）
        test_duration = int(os.environ.get('TEST_DURATION', 30))
        logger.info(f"开始长时间监控测试，持续时间: {test_duration}秒")
        
        # 启动监控
        monitor_task = asyncio.create_task(self.monitor.start())
        
        # 模拟消息
        for i in range(10):
            # 每3秒模拟一条新消息
            if i > 0:
                await asyncio.sleep(3)
            
            event = MagicMock()
            event.chat_id = 123456789
            event.message.id = i + 1
            
            # 手动调用消息处理方法
            with patch('modules.message_handler.process_message') as mock_process:
                mock_process.return_value = asyncio.Future()
                mock_process.return_value.set_result(i % 2 == 0)  # 偶数消息符合条件
                
                # 模拟收到新消息
                await self.monitor.handle_new_message(event)
                
                logger.info(f"模拟接收第 {i+1} 条消息")
        
        # 等待剩余的测试时间
        remaining_time = max(0, test_duration - 30)
        if remaining_time > 0:
            logger.info(f"继续监控 {remaining_time} 秒...")
            await asyncio.sleep(remaining_time)
        
        # 停止监控
        await self.monitor.stop()
        monitor_task.cancel()
        
        # 输出监控统计
        logger.info("长时间监控测试完成")
        self.monitor.display_stats()
        
        # 验证是否正确处理了所有模拟消息
        self.assertEqual(self.monitor.stats['total_messages'], 10)
        self.assertEqual(self.monitor.stats['filtered_messages'], 5)  # 偶数消息符合条件
        self.assertEqual(self.monitor.stats['processed_contracts'], 5)

def run_tests():
    """运行所有测试"""
    # 创建测试套件
    suite = unittest.TestSuite()
    
    # 添加会话持久性测试
    suite.addTest(TestSessionPersistence('test_session_persistence'))
    
    # 添加监控性能测试
    suite.addTest(TestMonitorPerformance('test_reconnection'))
    suite.addTest(TestMonitorPerformance('test_idle_detection'))
    suite.addTest(TestMonitorPerformance('test_message_handling'))
    suite.addTest(TestMonitorPerformance('test_long_running_monitoring'))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)

async def main():
    """主函数"""
    # 运行会话持久性测试
    test_session = TestSessionPersistence()
    test_session.setUp()
    await test_session.test_session_persistence()
    
    # 运行监控性能测试
    test_monitor = TestMonitorPerformance()
    test_monitor.setUp()
    await test_monitor.test_reconnection()
    await test_monitor.test_idle_detection()
    await test_monitor.test_message_handling()
    await test_monitor.test_long_running_monitoring()

if __name__ == '__main__':
    asyncio.run(main()) 
