import argparse,csv
from ggsr.data.paired_sr import pair_files
p=argparse.ArgumentParser();p.add_argument('--hr',required=True);p.add_argument('--lr',required=True);p.add_argument('--out',required=True);a=p.parse_args()
with open(a.out,'w') as f:
    w=csv.writer(f);w.writerow(['id','hr','lr']);w.writerows(pair_files(a.hr,a.lr))
