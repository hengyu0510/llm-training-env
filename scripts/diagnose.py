#!/usr/bin/env python3
"""Triage existing logs offline. Evidence identifies log and line, never copies credentials."""
import argparse
import json
from pathlib import Path
import re

# pattern, likely cause, alternatives, cheapest discriminating check, repair, side effect, regression
RULES=[
(r"cuda.*(?:unavailable|not available)|no cuda gpus|no nvidia driver","CUDA 设备初始化失败","分配为空、容器设备注入失败、驱动不可用","核对分配和容器内可见设备，再执行 L1","恢复已分配设备的容器映射","容器需重建实例","L1 CUDA 实际运算"),
(r"cuda.*(?:mismatch|insufficient driver)|driver version is insufficient","驱动与所加载 CUDA 运行时组合不兼容","加载到错误的 libcuda 或 PyTorch wheel","比对实际库路径、GPU 架构、目标 NGC release notes","恢复受支持的 digest 或请管理员处理驱动","依赖 ABI 可能改变","L1 与 L2"),
(r"undefined symbol|GLIBCXX_|undefined reference","扩展链接到了不匹配的共享库","编译器 ABI、重复安装 torch","比较扩展 ldd、受保护分发包路径和编译环境","用选定镜像工具链重建 wheel","需分发新 wheel","L1 对应算子"),
(r"flash.?attn.*(?:error|failed)|unsupported gpu architecture","目标架构或编译工具链不匹配","nvcc/GCC 组合、编译内存不足","查找第一条编译器错误并核对架构列表","更正目标架构并重新构建固定源码","wheel 体积和构建时间会变化","FlashAttention 前向与反向"),
(r"deepspeed.*(?:jit|compil|building)|building extension module","目标算子在首次运行中触发编译","旧缓存、未打包需要的 op","从日志确定 op 并检查 wheel 内 .so","按算子开关重建并预热","需要新的 ABI 指纹","在无编译权限节点运行真实 op"),
(r"(?:nccl|collective|watchdog).*(?:timeout|timed out)","进程组内至少一个 rank 未在期限内完成","前序 rank 异常退出、通信顺序错误、网络阻塞","按时间合并 rank 日志寻找首个错误","修复最早失败的 rank 或通信序列","改变 collective timeout 会延后故障发现","同分配 L2/L3"),
(r"nccl.*(?:hang|stuck)|collective.*hang","参与 collective 的 rank 未全部推进","rendezvous 成员或调用顺序不一致","检查各 rank 最后一步及 world size","统一成员、张量形状和 collective 顺序","涉及训练循环修改","多消息大小 L2/L3"),
(r"low bandwidth|slow collective|tcp fallback|bandwidth.*below","数据路径或拓扑与基准不同","掉速链路、慢 rank、CPU 绑定","对照同规模基准与 NCCL NET 日志","按实测修复接口、路由或链路","节点可能需要退出分配","L3/L5 transport 与 busbw"),
(r"low gpu util|gpu utilization.*low|dataloader.*stall","GPU 工作流发生等待","输入 I/O、CPU 线程或通信","对齐数据加载、kernel 与 collective 时间线","依证据调整预取、亲和性或存储","预取增加内存","短程训练和吞吐对比"),
(r"xid|uncorrectable ecc|single.node.*slow","特定设备或节点异常","链路故障、镜像漂移","对比相邻健康节点、ECC 及拓扑","请管理员隔离/维护已定位节点","分配可能变化","替换节点后全节点检查"),
(r"(checkpoint|save).*(?:permission|space|fail)|no space left","checkpoint 持久化失败","权限、inode、配额、并发写","检查目标挂载和 rank 错误时间","修正路径、配额或写入协调","修改保存位置影响恢复","L4 保存并重载"),
(r"(?:resume|load checkpoint|restore).*(?:error|fail|mismatch)","checkpoint 格式或状态与当前配置不匹配","不完整分片、优化器或并行布局改变","检查 manifest、分片和训练步号","恢复匹配布局或使用框架迁移流程","可能增加临时存储","L4 恢复后再更新一步"),
(r"(?:node|driver|image|environment).*(?:inconsistent|differ|drift)","节点环境漂移","挂载不一致、驱动不同","比较原始节点报告和运行时指纹","恢复已验证 digest、锁和挂载","需要重新创建作业","全节点一致性、L3/L5"),
(r"out of memory|cuda oom|oomkilled","实际分配的内存无法承载工作负载","重复 worker、显存碎片、异常序列长度","对照 rank 到设备映射、峰值和 batch","修正进程布局或显存预算","batch 调整可影响优化轨迹","目标形状 L4/L5")]
def diagnose(paths):
    hits={}
    for p in paths:
        with Path(p).open(errors="replace") as f:
            for i,line in enumerate(f,1):
                for pat,*detail in RULES:
                    if re.search(pat,line,re.I):
                        row=hits.setdefault(pat,dict(zip(("likely_cause","alternatives","verify","repair","side_effects","regression"),detail),evidence=[]))
                        if len(row["evidence"])<8:row["evidence"].append({"file":Path(p).name,"line":i,"pattern":pat})
    return {"findings":list(hits.values()),"status":"MATCHES" if hits else "INSUFFICIENT_EVIDENCE"}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("logs",nargs="+");a=p.parse_args()
    print(json.dumps(diagnose(a.logs),ensure_ascii=False,indent=2))
if __name__=="__main__":main()

