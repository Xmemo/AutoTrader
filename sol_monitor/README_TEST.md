# SOL监控测试指南

本文档提供了有关如何测试SOL监控机器人的会话持久性和监听性能的指南。

## 功能改进

1. **会话持久性**: 机器人现在使用会话字符串保存登录状态，避免每次都需要输入验证码
2. **监听性能增强**: 增加了自动重连、心跳检测和连接状态监控功能，确保长时间稳定运行

## 测试工具

项目提供了以下测试工具：

1. `test_monitor_performance.py`: 包含会话持久性和监控性能的单元测试
2. `test_continuous_monitoring.py`: 用于长时间运行监控的测试脚本
3. `run_test.py`: 集成测试运行工具，可以方便地运行各类测试

## 运行测试

### 使用测试运行工具

运行所有测试（不包括持续监控测试）:

```bash
python run_test.py
```

仅测试会话持久性:

```bash
python run_test.py --test session
```

仅测试监控性能:

```bash
python run_test.py --test performance
```

运行持续监控测试（默认1小时）:

```bash
python run_test.py --test continuous
```

指定持续监控测试的时长（例如：12小时）:

```bash
python run_test.py --test continuous --duration 43200
```

设置日志级别（DEBUG提供更详细的信息）:

```bash
python run_test.py --log-level DEBUG
```

使用自定义会话名称:

```bash
python run_test.py --session my_test_session
```

### 直接运行单个测试

会话持久性和监控性能测试:

```bash
python -m tests.test_monitor_performance
```

长时间持续监控测试:

```bash
python -m tests.test_continuous_monitoring
```

设置测试持续时间（通过环境变量）:

```bash
TEST_DURATION=7200 python -m tests.test_continuous_monitoring
```

## 会话持久性说明

1. 首次登录时，您需要输入验证码（和可能的二次验证密码）
2. 登录成功后，会话信息会保存在 `sessions/{session_name}_string.txt` 文件中
3. 后续启动时，会自动使用这个会话信息登录，无需再次输入验证码
4. 如果会话过期（通常几天或几周后），您可能需要重新登录

## 监控性能说明

改进的监控机制包括：

1. **自动重连**: 当检测到连接断开时，会自动尝试重新连接
2. **心跳检测**: 每分钟检查一次连接状态
3. **空闲检测**: 如果超过5分钟没有收到新消息，会检查连接并可能重新连接
4. **状态报告**: 定期输出监控状态，包括处理的消息数量等统计信息

## 故障排除

1. **连接问题**: 
   - 检查网络连接和代理设置
   - 检查Telegram API ID和API Hash是否正确
   - 如果持续连接问题，尝试删除会话文件重新登录

2. **验证码问题**:
   - 如果没有收到验证码，可以在Telegram应用中查看最近的消息
   - 如果验证码失效，可以重新请求

3. **会话过期**:
   - 删除 `sessions/{session_name}_string.txt` 文件
   - 重新运行程序进行登录

4. **监控不接收消息**:
   - 检查是否添加了正确的频道ID
   - 检查Telegram账号是否已加入这些频道
   - 检查日志中是否有错误信息 