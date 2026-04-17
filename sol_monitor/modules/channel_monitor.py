import logging
import asyncio
from telethon import events
from datetime import datetime, timedelta, timezone
from .message_handler import process_message, extract_plain_text

logger = logging.getLogger('sol_monitor')

# 定义本地时区 (UTC+8)
LOCAL_TZ = timezone(timedelta(hours=8))

class ChannelMonitor:
    def __init__(self, client, target_bot_id=None, channel_rules=None, ml_model=None):
        """
        初始化频道监听器
        :param client: Telegram 客户端
        :param target_bot_id: 目标机器人ID，用于发送提取的合约地址
        :param channel_rules: 频道规则配置，按频道ID选择筛选策略
        :param ml_model: 已加载的机器学习模型 Pipeline (可选)
        """
        self.client = client
        self.target_bot_id = target_bot_id
        self.channel_rules = channel_rules or {}
        self.ml_model = ml_model
        self.monitoring = False
        self.channels = []
        self.stats = {
            'total_messages': 0,
            'filtered_messages': 0,
            'processed_contracts': 0,
            'errors': 0
        }
        self.last_message_time = datetime.now(LOCAL_TZ)
        self.connection_check_interval = 60  # 秒
        self.max_idle_time = 300  # 5分钟无消息视为异常
        self.handler = None
        self.handlers = []  # 存储所有注册的事件处理程序
    
    def add_channel(self, channel_id):
        """
        添加要监听的频道
        :param channel_id: 频道ID
        """
        if channel_id not in self.channels:
            self.channels.append(channel_id)
            logger.info(f"添加监控频道: {channel_id}")
    
    def remove_channel(self, channel_id):
        """
        移除要监听的频道
        :param channel_id: 频道ID
        """
        if channel_id in self.channels:
            self.channels.remove(channel_id)
            logger.info(f"移除监控频道: {channel_id}")
    
    def clear_channels(self):
        """清空所有监听的频道"""
        self.channels = []
        logger.info("已清空所有监控频道")
    
    async def register_handlers(self):
        """注册所有消息处理程序"""
        # 注册新消息处理器
        new_message_handler = self.client.on(events.NewMessage(chats=self.channels))(self.handle_new_message)
        self.handlers.append(new_message_handler)
        
        # 注册用户状态更新处理器 (替代 Disconnect)
        user_update_handler = self.client.on(events.UserUpdate())(self.handle_user_update)
        self.handlers.append(user_update_handler)
        
        logger.info("已注册所有事件处理程序")
    
    async def handle_user_update(self, event):
        """处理用户状态更新事件，包括断线检测"""
        try:
            # 检查事件是否真的包含 user_id 和 offline/online 属性
            if hasattr(event, 'user_id') and hasattr(event, 'offline') and event.offline:
                 # 确保 client 已经连接并可以获取 me
                 me = await self.client.get_me()
                 if me and event.user_id == me.id:
                    logger.warning("检测到Telegram连接已断开 (UserUpdate offline)，尝试重新连接...")
                    # 添加延迟避免过于频繁的重连尝试
                    await asyncio.sleep(5)
                    await self.reconnect()
            #elif hasattr(event, 'online') and event.online:
            #    # 可以选择记录上线事件
            #    # logger.debug(f"用户 {event.user_id} 上线")
            #    pass
        except AttributeError as ae:
            logger.warning(f"处理 UserUpdate 时发生属性错误: {ae}. 事件对象: {event}")
        except Exception as e:
            logger.error(f"处理 UserUpdate 时发生意外错误: {e}")
    
    async def handle_new_message(self, event):
        """处理新消息事件"""
        # !!! 修改: 统一使用 UTC+8 时区处理时间 !!!
        current_time_local = datetime.now(LOCAL_TZ)
        event_time_utc = event.message.date # 这个已经是 timezone-aware (UTC)
        event_time_local = event_time_utc.astimezone(LOCAL_TZ) # 转换为本地时区
        
        # 使用转换后的本地时间计算延迟
        time_diff = (current_time_local - event_time_local).total_seconds()
        
        logger.info(f"!!! handle_new_message triggered for chat_id: {event.chat_id}, msg_id: {event.message.id} !!!")
        # 使用本地时间记录日志
        logger.info(f"    Event Time (UTC+8): {event_time_local.strftime('%Y-%m-%d %H:%M:%S')}, "
                   f"Process Time (UTC+8): {current_time_local.strftime('%Y-%m-%d %H:%M:%S')}, "
                   f"Delay: {time_diff:.2f}s")
        try:
            # 更新最后收到消息的时间 (使用带时区的本地时间)
            self.last_message_time = datetime.now(LOCAL_TZ)
            
            # 增加日志记录，帮助调试
            logger.debug(f"收到来自频道 {event.chat_id} 的新消息")
            
            # 更新统计信息
            self.stats['total_messages'] += 1
            
            # 处理消息, 传递模型
            result = await process_message(
                event,
                self.client,
                self.target_bot_id,
                channel_rules=self.channel_rules,
                ml_model=self.ml_model,
            )
            
            if result:
                self.stats['filtered_messages'] += 1
                self.stats['processed_contracts'] += 1
                logger.info(f"成功处理并发送合约地址，来自频道 {event.chat_id}")
            else:
                logger.debug(f"消息不符合筛选条件或已处理过，来自频道 {event.chat_id}")
                
        except Exception as e:
            self.stats['errors'] += 1
            logger.error(f"处理消息时出错: {str(e)}")
    
    async def start(self):
        """开始监听频道消息"""
        if self.monitoring:
            logger.warning("监控已经在运行中")
            return
        
        if not self.channels:
            logger.warning("没有设置要监控的频道，请先添加频道")
            return
        
        self.monitoring = True
        
        # 注册所有事件处理程序
        await self.register_handlers()
        
        logger.info(f"开始监控频道: {self.channels}")
        
        # 启动连接状态检查任务
        asyncio.create_task(self.connection_check_loop())
        
        # 输出频道监控状态
        asyncio.create_task(self.status_report_loop())
        
        # 保持监控运行
        while self.monitoring:
            if not self.client.is_connected():
                await self.reconnect()
            await asyncio.sleep(1)
    
    async def reconnect(self):
        """重新连接Telegram"""
        try:
            logger.info("尝试重新连接Telegram...")
            if not self.client.is_connected():
                await self.client.connect()
                
            if await self.client.is_user_authorized():
                logger.info("重新连接成功并已授权")
            else:
                logger.error("重新连接成功但未授权，需要重新登录")
                
        except Exception as e:
            logger.error(f"重新连接Telegram时出错: {str(e)}")
            await asyncio.sleep(5)  # 等待5秒后下次检查将重试
    
    async def connection_check_loop(self):
        """定期检查连接状态和消息接收情况"""
        while self.monitoring:
            try:
                # 检查连接状态
                if not self.client.is_connected():
                    logger.warning("检测到连接已断开，尝试重新连接...")
                    await self.reconnect()
                
                # 检查是否长时间未收到消息 (使用带时区的本地时间比较)
                now_local = datetime.now(LOCAL_TZ)
                idle_time = now_local - self.last_message_time
                if idle_time > timedelta(seconds=self.max_idle_time):
                    logger.warning(f"已有 {idle_time.total_seconds():.0f} 秒未收到新消息 (自 {self.last_message_time.strftime('%H:%M:%S %Z%z')})，可能连接异常")
                    
                    # 发送ping消息检测连接
                    try:
                        me = await self.client.get_me()
                        if me:
                            logger.info(f"连接检测成功，用户: {me.first_name}")
                            # 重置计时器 (使用带时区的本地时间)
                            self.last_message_time = datetime.now(LOCAL_TZ)
                    except Exception as e:
                        logger.error(f"连接检测失败: {str(e)}")
                        await self.reconnect()
            
            except Exception as e:
                logger.error(f"连接检查循环中出错: {str(e)}")
            
            await asyncio.sleep(self.connection_check_interval)
    
    async def status_report_loop(self):
        """定期输出监控状态报告"""
        report_interval = 300  # 每5分钟输出一次状态
        while self.monitoring:
            try:
                # !!! 修改: 添加 get_me() 调用验证连接 !!!
                is_connected = self.client.is_connected()
                connection_ok = False
                me = None
                if is_connected:
                    try:
                        me = await self.client.get_me()
                        if me:
                            connection_ok = True
                        else:
                            logger.warning("状态报告：client.get_me() 返回 None，连接可能异常")
                    except Exception as e:
                        logger.error(f"状态报告：调用 client.get_me() 出错: {str(e)}")

                # 修改日志，明确显示最后消息时间的时区
                logger.info(f"监控状态: 连接={is_connected}, 验证={'OK' if connection_ok else 'FAIL'}, "
                           f"机器人={'@' + me.username if me else '未知'}, "
                           f"最后消息 (UTC+8)={self.last_message_time.strftime('%Y-%m-%d %H:%M:%S')}, "
                           f"已处理消息={self.stats['total_messages']}")
                self.display_stats()
            except Exception as e:
                logger.error(f"状态报告输出错误: {str(e)}")
            
            await asyncio.sleep(report_interval)
    
    async def stop(self):
        """停止监听频道消息"""
        if not self.monitoring:
            logger.warning("监控未运行")
            return
        
        self.monitoring = False
        
        # 移除所有注册的事件处理程序
        for handler in self.handlers:
            self.client.remove_event_handler(handler)
        self.handlers = []
        
        logger.info("停止监控频道")
        self.display_stats()
    
    def display_stats(self):
        """显示监控统计信息"""
        logger.info("=== 监控统计信息 ===")
        logger.info(f"总接收消息数: {self.stats['total_messages']}")
        logger.info(f"符合条件消息数: {self.stats['filtered_messages']}")
        logger.info(f"处理合约地址数: {self.stats['processed_contracts']}")
        logger.info(f"错误数: {self.stats['errors']}")
        logger.info("=====================")
    
    def reset_stats(self):
        """重置统计信息"""
        self.stats = {
            'total_messages': 0,
            'filtered_messages': 0,
            'processed_contracts': 0,
            'errors': 0
        }
        self.last_message_time = datetime.now(LOCAL_TZ)
        logger.info("已重置监控统计信息") 
