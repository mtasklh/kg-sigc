"""在 PyCharm 中打开本文件，修改下面的路径和运行范围，然后直接运行。"""
from pathlib import Path
from prepare import BASE

# 仅需把要运行的数据集改成你的真实路径。该目录内应当直接看到各类别子文件夹。"
IMAGES ={
    "UCM": r"D:\wmt\BaiduNetdiskDownload\UCM_dataset\Images",
    "AID":  r"D:\wmt\BaiduNetdiskDownload\AID_dataset\AID",
"NWPU": r"D:\wmt\BaiduNetdiskDownload\NWPU_dataset",
}
DATASETS = ["NWPU"]                 # 三个一起跑可改为 ["UCM", "AID", "NWPU"]
SPLIT = "all"                        # "1" / "2" / "3" / "4" / "all"
PRESET = "standard"                # quick 仅用于检查，standard 为已验证配置，full 扩大搜索
SEEDS = [42, 123, 3407]            # 固定图像与类别划分，重复训练 3 次
VGG_BATCH = 16                     # 显存不足改成 8 或 4
WEIGHTS = ""                      # 可留空自动下载，或填本地 VGG16 的 .pth 文件路径
FLIP = False                       # True 为额外水平翻转取均值，首次计算耗时增加
MODE = "train"                     # check 只查目录，validate 只选参数，train 完整训练测试
OUTPUT = BASE / "results" / PRESET
DEVICE = "auto"                    # auto / cpu / cuda

def launch():
    import torch
    from run import main
    if MODE not in ['check','validate','train']: raise ValueError(MODE)
    if not DATASETS: raise ValueError('请在 start.py 填写 DATASETS。')
    for ds in DATASETS:
        if not Path(IMAGES[ds]).is_dir():
            raise FileNotFoundError(f'{ds} 目录不存在。请在 start.py 中修改 IMAGES。当前路径为 {IMAGES[ds]}')
    print('PyTorch',torch.__version__,'GPU',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    for ds in DATASETS:
        args=['--dataset',ds,'--images',str(IMAGES[ds]),'--split',str(SPLIT),'--preset',PRESET,
              '--seeds',*map(str,SEEDS),'--vgg-batch',str(VGG_BATCH),'--out',str(OUTPUT)]
        if DEVICE!='auto': args+=['--device',DEVICE]
        if WEIGHTS: args+=['--weights',str(WEIGHTS)]
        if FLIP: args+=['--flip']
        if MODE=='check': args+=['--check-only']
        if MODE=='validate': args+=['--validate-only']
        main(args)
if __name__=='__main__': launch()
