# Training commands

Run from repository root. All commands below are dry runs; append `--run` only for fresh training.

```sh
python train.py --config configs/Stage41_6_GI_All_A000_Seed100_Workers8_p128_45k.yml --route All_A000
python train.py --config configs/Stage41_6_GI_All_A025_Seed100_Workers8_p128_45k.yml --route All_A025
python train.py --config configs/Stage41_6_GI_All_A050_Seed100_Workers8_p128_45k.yml --route All_A050
python train.py --config configs/Stage41_6_GI_All_A075_Seed100_Workers8_p128_45k.yml --route All_A075
python train.py --config configs/RetinexFormer_LOLv2_real_IANS_v3_GI_seed100_p128_45k.yml --route All_A100
python train.py --config configs/Stage41_6_GI_FeatureOnly_Hard_Seed100_Workers8_p128_45k.yml --route FeatureOnly_Hard
python train.py --config configs/Stage41_6_GI_EnhancedOnly_Hard_Seed100_Workers8_p128_45k.yml --route EnhancedOnly_Hard
python train.py --config configs/Stage41_6_GI_MapOnly_Hard_Seed100_Workers8_p128_45k.yml --route MapOnly_Hard
python train.py --config configs/Stage41_6C_GI_All_A000_Seed200_Workers8_p128_45k.yml --route All_A000
python train.py --config configs/Stage41_6C_GI_All_A025_Seed200_Workers8_p128_45k.yml --route All_A025
python train.py --config configs/Stage41_6C_GI_All_A050_Seed200_Workers8_p128_45k.yml --route All_A050
python train.py --config configs/Stage41_6C_GI_All_A075_Seed200_Workers8_p128_45k.yml --route All_A075
python train.py --config configs/RetinexFormer_LOLv2_real_IANS_v3_GI_seed200_p128_45k.yml --route All_A100
python train.py --config configs/Stage41_6C_GI_FeatureOnly_Hard_Seed200_Workers8_p128_45k.yml --route FeatureOnly_Hard
python train.py --config configs/Stage41_6C_GI_EnhancedOnly_Hard_Seed200_Workers8_p128_45k.yml --route EnhancedOnly_Hard
python train.py --config configs/Stage41_6C_GI_MapOnly_Hard_Seed200_Workers8_p128_45k.yml --route MapOnly_Hard
python train.py --config configs/Stage41_6C_GI_All_A000_Seed300_Workers8_p128_45k.yml --route All_A000
python train.py --config configs/Stage41_6C_GI_All_A025_Seed300_Workers8_p128_45k.yml --route All_A025
python train.py --config configs/Stage41_6C_GI_All_A050_Seed300_Workers8_p128_45k.yml --route All_A050
python train.py --config configs/Stage41_6C_GI_All_A075_Seed300_Workers8_p128_45k.yml --route All_A075
python train.py --config configs/RetinexFormer_LOLv2_real_IANS_v3_GI_seed300_p128_45k.yml --route All_A100
python train.py --config configs/Stage41_6C_GI_FeatureOnly_Hard_Seed300_Workers8_p128_45k.yml --route FeatureOnly_Hard
python train.py --config configs/Stage41_6C_GI_EnhancedOnly_Hard_Seed300_Workers8_p128_45k.yml --route EnhancedOnly_Hard
python train.py --config configs/Stage41_6C_GI_MapOnly_Hard_Seed300_Workers8_p128_45k.yml --route MapOnly_Hard
```
