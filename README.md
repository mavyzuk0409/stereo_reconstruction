# 撮影画像からのステレオ3次元復元

1台のカメラを移動して撮った左右画像から、平行化画像、視差、奥行き、RGB付き点群を生成する。左右画像には同じ固定チェッカーボードが写り、シーンが静止していることを前提とする。出力座標系は平行化後の左カメラ基準で、右向きが $+X$、下向きが $+Y$、前方が $+Z$。長さの単位は mm、画像座標と視差の単位は px である。

## 再現手順

Python 3.12 と uv を使う。プロジェクトのルートで引数なしで実行すると，SSDによるシーンの復元結果が `output/<実行日時>/` に保存される．

```sh
uv sync --locked
uv run --locked python main.py
uv run --locked python -m pytest -q
uv run --locked ruff check src tests main.py
```

校正用画像は `data/calibration/`、左右画像は `data/stereo/view1.JPG` と `view2.JPG` に置く。`src/stereo/config.py` で内側交点数（横9 × 縦6）、格子間隔（25 mm）、最少校正枚数（5枚）を指定する。EXIF方向を補正し、元の画素数で処理する。既知の撮影条件の不一致はエラー、EXIFの欠損は `calibration/intrinsic.json` の `capture_warnings` に記録する。

既定の探索範囲は光軸方向の深度750〜10000 mmである．この撮影ペアで手前の物体と遠景を比較するための実験条件であり，校正値から式(15.39)で整数視差の範囲を求める．撮影対象に応じて `--depth-mm NEAR FAR` で変更する．範囲外の物体にも範囲内の視差が割り当てられ得る．左右整合性だけでは誤対応をすべて除去できない．

`--board-only` で従来のボード付近の探索を再現できる．平行化したボード交点の最小視差を切り下げ，最大視差を切り上げ，両端に2 pxを加える．`--depth-mm` との併用はできない．3手法を比較する場合は `--methods` に列挙する．

```sh
uv run --locked python main.py --output output/scene
uv run --locked python main.py --view output/scene/ssd/pointcloud.ply
uv run --locked python main.py --methods ssd sgm graphcut --board-only --output output/board
uv run --locked python main.py --methods ssd --depth-mm 900 4500 --output output/room
```

`--view` はOpen3DでPLYの全頂点とRGBを読み込み，左カメラから前方を見る向きで表示する．対話表示にはデスクトップ環境を使う．このMacではOpen3D 0.20.0が外部のlibusbを要求したため，動作を確認した0.19.0を使用する．画面上の回転や拡大は保存座標に影響しない．

`--window` はSSD・SGMの奇数窓幅（既定5）、`--lr-tolerance-px` は左右整合性の許容差（既定1 px）、`--max-sweeps` はグラフカットの全ラベル巡回数の上限（既定2）である。計算条件とライブラリのバージョンを `experiment.json` に保存する。

## 教科書の数式とコード

式番号とページ番号は『ディジタル画像処理 改訂第二版』の誌面に対応する。教科書の内部パラメータ行列 $A$ をコードでは `K`、基線長 $b$ を `baseline_mm` と記す。焦点距離 $f$ と画素間隔 $\delta_u,\delta_v$ から、画素単位の焦点距離 $f_x=f/\delta_u,\ f_y=f/\delta_v$ を得る。

### 1. 輝度変換と補間

`image_processing.py` の `rgb_to_gray` は式(3.32)、p.78の輝度成分 $Y=0.299R'+0.587G'+0.114B'$ を用いる。JPEGから得た符号化済みのRGB値にこの重みを適用し、マッチングの直前に8ビットへ丸める。撮影機器や色域の違いを含むため、物理的な輝度の測定値とは区別する。

平行化画像は、出力画素から元画像へ逆写像して標本化する。`bilinear` は式(8.29)、p.183のバイリニア補間を用いる。入力座標の小数部を $a,b$、整数部を原点とした近傍の値を $I_{ij}$ とすると、

$$
I=(1-a)(1-b)I_{00}+a(1-b)I_{10}+(1-a)bI_{01}+abI_{11}.
$$

この手順は画像の幅・高さを保つ。元画像の外に対応する画素には無効マスクを付け、実際の黒画素と区別する。

### 2. 透視投影、校正、平行化

`evaluation/reprojection.py` は式(15.2)、(15.6)、(15.7)の座標変換を順に計算する。世界座標 $P_w$ に対して、

$$
P_c=RP_w+t,\qquad (x,y)=(X_c/Z_c,Y_c/Z_c),\qquad
(u,v)=(f_x x+c_u,\ f_y y+c_v).
$$

最後の式は理想カメラの投影である。実画像には、校正時のOpenCVの5係数モデルを追加する。$r^2=x^2+y^2,\ g=1+k_1r^2+k_2r^4+k_3r^6$ とおき、
$x_d=xg+2p_1xy+p_2(r^2+2x^2)$、$y_d=yg+p_1(r^2+2y^2)+2p_2xy$ を画素座標へ投影する。`geometry/distortion.py` がこの歪みを計算する。`calibration/intrinsic.py` は複数のボード姿勢から内部行列と歪み係数を推定する。全体の再投影RMSEは、全交点の画素誤差の二乗距離を足し、全交点数で割って平方根を取る。

`calibration/extrinsic.py` は左右それぞれで固定ボードからカメラへの姿勢を求める。式(15.2)を両カメラに適用し、世界座標を消去すると $R_{21}=R_2R_1^\mathsf T,\ t_{21}=t_2-R_{21}t_1$ となる。$E=[t_{21}]_\times R_{21}$、$F=K_R^{-\mathsf T}EK_L^{-1}$ は式(15.18)、(15.22)で、歪みを除いた同次画素座標について $m_R^\mathsf T Fm_L=0$ が成り立つ〔式(15.23)〕。

`geometry/rectification.py` は左カメラから見た右光学中心 $C_R=-R_{21}^\mathsf Tt_{21}$ の方向を新しい $X$ 軸に取り、両カメラで同じ内部行列を使う。ボードの観測交点はレンズ歪みを逆算してから平行化し、左右の $v$ 座標差を測る。一方、画像の再標本化には順方向の歪みモデルを使い、平行化画素に対応する元画像の座標を求める。

### 3. 視差探索とマッチング

左基準の正の視差を $d=u_L-u_R$ とする。平行ステレオでは両画像の $v$ が一致する〔式(15.36)–(15.38)、pp.343–344〕。物理的な奥行き $[Z_{\min},Z_{\max}]$ を指定したときの整数候補は、

$$
d_{\min}=\lceil f_x b/Z_{\max}\rceil,\qquad
d_{\max}=\lfloor f_x b/Z_{\min}\rfloor.
$$

`matching/disparity_range.py` はこの範囲と、正の整数視差・画像幅の制約との共通部分を取る。

**SSD** は式(15.40)、p.347に従う。画素 $p=(u,v)$ の窓 $W_p$ 内で次の和を最小にする整数視差を選ぶ。

$$
C(p,d)=\sum_{(i,j)\in W_p}\left[I_L(i,j)-I_R(i-d,j)\right]^2,\qquad
\hat d(p)=\arg\min_d C(p,d).
$$

SSDの計算では `matching/ssd.py` が列方向と行方向に64ビットの移動和を求める．同じ左右の窓対から得た二乗差和で左右それぞれの最小値を更新する．窓全体が有効な候補だけを採用し，同値なら小さい視差を選ぶ．SGMの入力には `matching/cost.py` が積分画像で求めた同じ窓コストを使う．

**SGM** は教科書p.348で紹介される手法の詳細をHirschmüllerの漸化式で補う。`matching/sgm.py` は上式の窓SSDをデータコストとし、上下左右の4方向で計算する。$q=p-r,\ M=\min_k L_r(q,k)$ とおくと、

$$
L_r(p,d)=C(p,d)+\min\{L_r(q,d),L_r(q,d-1)+P_1,L_r(q,d+1)+P_1,M+P_2\}-M,
\qquad \hat d(p)=\arg\min_d\sum_r L_r(p,d).
$$

開始画素と有効候補のない先行画素の直後では $L_r=C$ とする。窓面積 $n$ に対し既定値は $P_1=8n,\ P_2=64n$。4方向、窓SSD、ペナルティ値はこの実験の選択である。[Hirschmüller, IEEE TPAMI, 2008](https://elib.dlr.de/55367/)

**グラフカット** は式(15.41)、p.348のデータ項と平滑化項を使う。$\mathcal N$ は有効画素間の右・下の辺を各1回数えた集合である。

$$
E(D)=\sum_p [I_L(u,v)-I_R(u-D_p,v)]^2+
\sum_{\{p,q\}\in\mathcal N}w_{pq}\,[D_p\ne D_q].
$$

第1項は中心画素1点の二乗差である。第2項には $\rho_d(s)=[s>0]$（Potts距離）と、輝度差に応じて非増加となる重み $w_{pq}=\operatorname{round}(\lambda\,16/(16+|I_p-I_q|))$ を選んだ。既定値は $\lambda=16$。`matching/graphcut.py` は全画像の各画素について、現在の視差を保つか $\alpha$ へ変更するかを1回の最小カットで決める。`matching/maxflow.py` が整数容量の残余グラフ上で最大フローを計算する。各ラベルを一巡してエネルギーが変化しないとき、または巡回数の上限で停止する。多ラベル全体に対しては近似解である。[Boykov, Veksler and Zabih, IEEE TPAMI, 2001](https://www.cs.cornell.edu/rdz/Papers/BVZ-pami01-final.pdf)

### 4. 左右整合性と3次元復元

`matching/consistency.py` は右基準でも視差の大きさを正に保ち、左画素に対して $|d_L(u,v)-d_R(u-d_L(u,v),v)|\leq\tau$ を確認する。対応先が画像外、視差が無効、または許容差を超えた場合、深度と視差を NaN にする。

`geometry/depth.py` と `geometry/pointcloud.py` は式(15.39)、p.344を、共通の主点と画素単位の焦点距離で表した次式を使う。

$$
Z=\frac{f_x b}{d},\qquad X=\frac{(u-c_u)Z}{f_x},\qquad Y=\frac{(v-c_v)Z}{f_y}.
$$

$Z$ は平行化後の光軸方向の奥行きである。PLYには各有効画素の $(X,Y,Z)$ と左平行化画像のRGB値を保存する。

## 出力の読み方

| 出力 | 内容 |
|---|---|
| `calibration/` | 内部・外部パラメータ、$E,F$、座標変換、画像ごとの再投影誤差、平行化後の交点残差 |
| `rectification/` | 原解像度の左右RGB画像と、元画像を参照できる領域のマスク |
| `ssd/`、`sgm/`、`graphcut/` | `disparity.npy`（px）、`depth.npy`（mm）、同一色尺度の表示用PNG、`pointcloud.ply`。グラフカットでは左右の初期値・巡回ごとの `energy.json` も保存 |
| `comparison/` | 3手法の視差・深度の比較図、`metrics.csv`、観測交点で比較した `board_correspondences.csv` |
| `experiment.json` | 実行条件、採用した視差範囲、対応する奥行き、バージョンと親プロセスの最大常駐メモリ |

視差画像はmagmaで無効画素を薄灰色（`#dddddd`），深度画像はviridisで無効画素を白色として表示する．量ごとに全手法で同じ表示範囲を用いる．比較図だけを間引き，各手法のPNGとNPYは原解像度を保つ．

有効画素率の分母は左画像の全画素である．`metrics.csv` の `matching_seconds` は左右の探索時間（初回JITコンパイルを含み得る），`cost_seconds` は事前のコスト構築時間，`peak_worker_rss_bytes` はマッチング用プロセスの最大常駐メモリを示す．SSDは左右を同時に処理し，コスト計算を探索時間に含めるため `cost_seconds` は0となる．

画像サイズを $H \times W$，候補数を $D$ とすると，SSDは視差候補全体の保存を要しない．一時ファイルのうち，SGMのコストと部分和には $8HWD$ バイト，グラフカットのコストには $4HWD$ バイトが必要になる．この撮影ペアの既定範囲（988候補）ではそれぞれ約193 GB，97 GBとなる．これらは順番に実行し，作業領域を再利用する．

稠密な真値がある場合は、平行化後の左画像と同じ座標系・サイズのNPYを `--reference-disparity`（px）または `--reference-depth`（mm）で指定する。無効な真値はNaNとする。両者が有限の画素でMAEとRMSEを計算し、視差には絶対誤差が1 pxを超える割合も記録する。真値を指定しない場合、これらの誤差欄は空欄になる。ボード交点の比較では、観測された左右交点の視差と、左交点を最寄り画素に丸めた位置の推定視差を使う。このボードは姿勢推定に使用し，`--board-only` では探索範囲の設定にも使用する．
