# Taipei House Price Model Report

## Training Data
- Input CSV: `/Users/deo/Desktop/Housing/591_house_price.csv`
- City filter: `台北市`
- Final training-ready rows: `79,669`
- Train/test split: `63,735` / `15,934` rows
- Train dates: `2019-01-01` to `2023-03-01`
- Test dates: `2023-03-01` to `2024-07-01`

## Cleaning Choices
- Removed exact duplicates: `150`
- Removed special transactions: `12,095`
- Removed invalid target/area rows: `0`
- Removed extreme outlier rows: `1,639`
- Dropped leakage columns: `總價元`, `單價元平方公尺`, `單價元/坪`, `貸款可負擔性`, `車位總價元`

## Holdout Metrics
| Metric | Model | Median baseline |
|---|---:|---:|
| MAE (TWD) | 2,116,253.7323 | 9,603,331.2926 |
| Median AE (TWD) | 1,487,180.5955 | 6,750,000.0000 |
| RMSE (TWD) | 3,240,990.4934 | 14,589,723.2247 |
| MAPE (%) | 10.1148 | 52.5113 |
| Median APE (%) | 8.4180 | 36.7983 |
| RMSLE | 0.1338 | 0.5964 |
| R2 | 0.9470 | -0.0740 |

## Feature Sets
- Numeric features (90): `年_西元`, `月`, `土地移轉總面積平方公尺`, `建物移轉總面積平方公尺`, `車位移轉總面積平方公尺`, `主建物面積`, `附屬建物面積`, `陽台面積`, `新青安`, `疫情`, `特殊交易`, `緯度`, `經度`, `嫌惡設施_500內`, `嫌惡設施_500到1000`, `學校_500內`, `學校_500到1000`, `公園_500內`, `公園_500到1000`, `公車站_500內`, `公車站_500到1000`, `捷運站_500內`, `捷運站_500到1000`, `M1b貨幣供給額(億元)`, `M2貨幣供給額(億元)`, `五大行庫平均房貸利率(%)`, `收盤`, `失業率(%)`, `營造業指數值`, `投資率`, `儲蓄率`, `季`, `景氣領先&同時指標綜合指數(點)`, `景氣同時指標綜合指數`, `消費者物價指數`, `租金指數`, `期中人口(人)`, `平均匯率(元/美元)`, `經濟成長率(%)`, `國內生產毛額GDP(名目值，百萬元)`, `平均每人GDP(名目值，元)`, `國民所得毛額GNI(名目值，百萬元)`, `平均每人GNI(名目值，元)`, `國民所得(名目值，百萬元)`, `平均每人所得(名目值，元)`, `住宅價格指數`, `信義房屋房價季指數`, `房價所得比`, `貸款負擔率`, `綜合所得總額-平均數(萬元)`, `建物現況格局-房`, `建物現況格局-廳`, `建物現況格局-衛`, `建物型態_住宅大樓`, `建物型態_公寓`, `建物型態_其他`, `建物型態_其他-商`, `建物型態_其他-工`, `建物型態_其他-農`, `建物型態_套房`, `建物型態_華廈`, `建物型態_透天厝`, `房齡`, `總使用面積`, `房屋格局指數`, `嫌惡設施_onehot`, `學校_onehot`, `公園_onehot`, `公車站_onehot`, `捷運站_onehot`, `便利設施指數`, `交易年_模型`, `交易月_模型`, `交易季度_模型`, `交易月份序號_模型`, `建築年_模型`, `建築月_模型`, `房齡_模型`, `移轉層次_數值`, `總樓層數_數值`, `樓層比例`, `是否一樓`, `是否頂樓`, `是否地下`, `土地建物面積比`, `主建物面積占比`, `附屬建物面積占比`, `陽台面積占比`, `車位面積占比`, `是否含車位`
- Categorical features (8): `縣市`, `鄉鎮市區`, `交易標的`, `都市土地使用分區`, `主要用途`, `主要建材`, `車位類別`, `建物型態`

## Files
- `house_price_model.joblib`: trained preprocessing + model bundle
- `train_features.csv`: leakage-safe training split
- `test_features.csv`: leakage-safe temporal holdout split
- `metrics.json`: machine-readable metrics and metadata