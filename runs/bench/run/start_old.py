import numpy as np, soundfile as sf, torch, acoustic as a, vocoder
net=vocoder.load_int8(a.Acoustic(),a.MODEL); voc=vocoder.load_int8(); real=a.phonemes
S='''代码改了三行。 测试完成了。 大家都在等你。 错误已经修好了。 到时间了。 菜已经做好了。 地址不正确。 从今天开始。 打开文件。 草稿写完了。 等一下再说。 东西找到了。 贝壳很漂亮。 班车来了。 共有三个。 告诉他吧。 他们到了。 太晚了。 特别好。 跑完了。 看完了。 开始吧。
报告写好了。 备份失败了。 部署成功了。 服务器重启了。 登录失败了。 当前没有任务。 提交已经合并。 通知已经发送。 更新完成了。 构建失败了。 工作结束了。 检查通过了。 警告有两个。 权限不够。 请稍等。 这个文件很大。 正在下载。 查询结果为空。 程序出错了。 数据已经保存。 日志太长了。 自动保存完成。 磁盘快满了。 可以开始了。 配置有问题。 不用担心。'''.split()
for i,t in enumerate(S):
    for tag in 'a':
        if tag=='a': a.phonemes=real
        if tag=='b': a.phonemes=lambda x:[(',',0,-1)]+real(x)[1:]
        if tag=='c': a.phonemes=lambda x:[('^',0,-1),(',',0,-1)]+real(x)[1:]
        x=a.synthesize(t,net,voc).numpy(); sf.write(f'/tmp/var/{tag}{i:02d}.wav',x*min(.12/np.sqrt(np.mean(x**2)),.95/abs(x).max()),24000); open(f'/tmp/var/{tag}{i:02d}.txt','w').write(t)
