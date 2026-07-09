# 公式说明

所有维度默认省略 batch size `B` 和点数 `N`，只写单个点 `i` 的特征维度。

## 0. 输入变量

GeoPT 主干输入：

$U_i=[X_i,F_i] \in \mathbb{R}^{14}$


原始点特征写成：

```math
R_i=[X_i,0,V_i]\in\mathbb{R}^{7}
```

各部分含义是：
```math
X_i ∈ R^3      \quad 坐标; \qquad 
V_i ∈ R^3  \quad    法向量
```

而$F_i$是：

```math
F_i=[R_i,P_i]\in\mathbb{R}^{11}
```

其中：

```math
P_i\in\mathbb{R}^{4}
```

是 GeoPT原文由输入计算得到的prompt 特征。


## 1. 条件对齐坐标系

由条件 $c= [Mach, \alpha, \beta]$ 构造来流方向。对于AirCraft数据集, 原文手动设定速度场为：

```math
u(c)=[\cos\alpha\cos\beta,\ \sin\alpha,\ \cos\alpha\sin\beta]\in\mathbb{R}^{3}
```

第一个基向量：

```math
e_1=\mathrm{normalize}(u(c))\in\mathbb{R}^{3}
```

取一个参考上方向 `a=[0,1,0]`，构造第二个基向量：

```math
e_2=
\mathrm{normalize}\left(a-(a^\top e_1)e_1\right)
\in\mathbb{R}^{3}
```

第三个基向量：

```math
e_3=e_1\times e_2\in\mathbb{R}^{3}
```

条件对齐旋转矩阵：

```math
R_c=[e_1,e_2,e_3]\in\mathbb{R}^{3\times3}
```

把坐标和三维向量特征旋转到这个坐标系：

```math
\tilde{X}_i=X_iR_c\in\mathbb{R}^{3}
```

```math
\tilde{V}_i=V_iR_c\in\mathbb{R}^{3}
```

## 2. 构造局部 patch

对每个中心点 `i`，在条件对齐后的坐标中找 `K` 个邻居：

```math
\mathcal{N}_i=\{n_{i,0},n_{i,1},...,n_{i,K-1}\}
```

第一个邻居就是中心点自己：

```math
n_{i,0}=i
```

邻居搜索使用欧氏距离：

```math
d(i,j)=\|\tilde{X}_i-\tilde{X}_j\|_2^2
```

## 3. 构造 patch 信号

对中心点 `i` 的第 `m` 个邻居 `n_{i,m}`，构造局部 patch 信号：

```math
q_{i,m}
=
[
\tilde{X}_{n_{i,m}}-\tilde{X}_i,\ 
\tilde{V}_{n_{i,m}},\ 
\tilde{V}_{n_{i,m}}^{(1)}
]
```

维度是：

```math
q_{i,m}\in\mathbb{R}^{d_q}
```

对于AirCraft数据集：

$$
d_q = 7, \quad
q_{i,m}: 3维相对坐标 + 3维法向量 + 1维法向量第一个分量
$$

把一个点的 `K` 个邻居组合起来，得到patch特征：

```math
q_i=
\begin{bmatrix}
q_{i,0}\\
q_{i,1}\\
\vdots\\
q_{i,K-1}
\end{bmatrix}
\in\mathbb{R}^{K\times d_q}
```

## 4. 时域到频域

设 DCT变换矩阵为：

```math
T\in\mathbb{R}^{K\times K}
```
其中![alt text](image.png)

其中，$a_0=\sqrt{1/K}, a_r=\sqrt{2/K}, r > 0.$ 

对 patch 维度 `m` 做变换。频域系数为：

```math
C_{i,r,a}
=
\sum_{m=0}^{K-1}
T_{r,m}q_{i,m,a}
```

即$C_i=Tq_i$

其中：

```text
r = 0,...,K-1
m = 0,...,K-1
a = 1,...,d_q; 其中d_q=7
```

所以$q_i$变换后的特征为：

```math
C_i\in\mathbb{R}^{K\times d_q}
```


## 5. 在频域学习残差
因为cond信息对于单个case的不同点是相同的，所以不能直接放到DCT中，否则信息主要落在低频mode上，高频mode得不到cond的修正。

先把条件cond `c` 投影成频域 bias， $W_1$是MLP+GeLU+MLP：

```math
b_c=W_1(c)\in\mathbb{R}^{d_q}
```

对每个频率 mode 的系数：

```math
\Delta C_{i,r}
=
W_2\left(\mathrm{LN}(C_{i,r})+b_c\right)
\in\mathbb{R}^{d_q}
```

更新频域特征：

```math
\hat{C}_{i,r}
=
C_{i,r}
+
\Delta C_{i,r}
```

所以：

```math
\hat{C}_i\in\mathbb{R}^{K\times d_q}
```

## 6. 频域回到时域

把更新后的频域特征逆变换回时域：

```math
\hat{q}_{i,m,a}
=
\sum_{r=0}^{K-1}
T_{r,m}\hat{C}_{i,r,a}
```

即 $\hat{q}_i=T^T\hat{C}_i$

所以：

```math
\hat{q}_i\in\mathbb{R}^{K\times d_q}
```


## 7. 池化成点级频域特征

从 `\hat{q}_i` 取三种统计量：

```math
\hat{q}_{i,0}\in\mathbb{R}^{d_q}
```

```math
\mathrm{mean}_m(\hat{q}_{i,m})\in\mathbb{R}^{d_q}
```

```math
\mathrm{max}_m(\hat{q}_{i,m})\in\mathbb{R}^{d_q}
```

拼接：

```math
p_i=
[
\hat{q}_{i,0},\
\mathrm{mean}_m(\hat{q}_{i,m}),\
\mathrm{max}_m(\hat{q}_{i,m})
]
\in\mathbb{R}^{3d_q}
```

过投影 MLP：

```math
z_i=MLP(p_i)\in\mathbb{R}^{d_z}
```

当前脚本里：$d_z = 64$


`z_i` 就是每个点最终得到的频域分支特征。

## 8. 门控融合到 GeoPT 主干

GeoPT 主干第 `l` 层正常更新：

```math
h_i^l=\mathrm{TransolverBlock}_l(h_i^{l-1})
\in\mathbb{R}^{256}
```

把主干 hidden 和频域特征拼接：

```math
a_i^l=[h_i^l,z_i]\in\mathbb{R}^{256+d_z}
```

生成待加入主干的残差：

```math
\delta_i^l=F_l(a_i^l)\in\mathbb{R}^{256}
```

生成门控：

```math
g_i^l=\sigma(G_l(a_i^l))\in\mathbb{R}^{256}
```

门控融合：

```math
\tilde{h}_i^l
=
h_i^l
+
g_i^l\odot\delta_i^l
\in\mathbb{R}^{256}
```

再把融合后的 hidden 送入下一层：

```math
h_i^{l+1}
=
\mathrm{TransolverBlock}_{l+1}(\tilde{h}_i^l)
```

