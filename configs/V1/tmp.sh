

mix_fineweb_cci4
single_benchmark_train  benchmark数据
single_benchmark
single_cci4_zh
single_dclm-edu
single_dclm
single_fineweb_edu
single_pretrain_mini
python3 run.py configs/V1/single_K12-syn.yaml
python3 run.py configs/V1/single_ni_benchmark.yaml
python3 run.py configs/V1/single_starcoderdata.yaml


cd /mnt/models/CODE/data-convert


python3 run.py configs/V1/single_ultrafineweb_en.yaml
python3 run.py configs/V1/single_ultrafineweb_en_l3-qa.yaml

python3 run.py configs/V1/single_ultrafineweb_zh_l3-qa.yaml  #NPC


 
5
python3 run.py configs/V1/single_math-high.yaml
python3 run.py configs/V1/single_cosmopedia_auto_math_text_L1.yaml
python3 run.py configs/V1/single_rewritten_v1_ebook_20260711.yaml  #夯
python3 run.py configs/V1/single_ultrafineweb_zh_l3-mutil.yaml  #NPC

7
python3 run.py configs/V1/single_pretrain.yaml
python3 run.py configs/V1/single_cosmopedia_khan.yaml
python3 run.py configs/V1/single_wikihow.yaml
python3 run.py configs/V1/single_ultrafineweb_en_l3-mutil.yaml   #夯

12
python3 run.py configs/V1/single_rewritten_v1_20260706.yaml
python3 run.py configs/V1/single_cosmopedia_openstax.yaml
python3 run.py configs/V1/single_wiki2026.yaml
python3 run.py configs/V1/single_ultrafineweb_zh.yaml   #夯

14
python3 run.py configs/V1/single_cosmopedia_stanford_L1.yaml
python3 run.py configs/V1/single_babylm.yaml
python3 run.py configs/V1/single_zh_cc_high_loss1_T0.yaml 

16
python3 run.py configs/V1/single_cosmopedia_stories.yaml
python3 run.py configs/V1/single_cci4_code_high_L1.yaml
python3 run.py configs/V1/single_zh_cc_high_loss0_T0.yaml



18
python3 run.py configs/V1/single_cosmopedia_web_samples_v2.yaml
python3 run.py configs/V1/single_cci4_stack.yaml
python3 run.py configs/V1/single_zh_cc_high_loss2_T0.yaml


22
python3 run.py configs/V1/single_cosmopedia_wikihow_L1.yaml
python3 run.py configs/V1/single_cci4_wiki_L1.yaml   
python3 run.py configs/V1/single_ultrax-ultrafineweb-en.yaml