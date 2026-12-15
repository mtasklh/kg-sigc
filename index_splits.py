"""Export the class split lists in a single, human-readable CSV."""
from prepare import DATASETS,BASE,get_split,save_csv
def main():
    table=[]
    for ds in DATASETS:
        for i in range(1,5):
            c=get_split(ds,i)
            table.append((ds,i,f"{len(c['seen'])} / {len(c['unseen'])}",
                '图 6 类别名单' if i==1 else '新生成（仅数量来自表 2）',
                c.get('seed',''),', '.join(c['seen']),', '.join(c['unseen'])))
    save_csv(BASE/'splits'/'all_classes.csv',['数据集','组别','已见 / 未见','类别划分来源','类别划分种子','已见类','未见类'],table)
if __name__=='__main__': main()
