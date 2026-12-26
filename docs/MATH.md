# The maths

[Türkçe](MATH.tr.md)

A batch is a matrix with one example per row. $G$ always means "the derivative of the loss with respect to this layer's output"; it arrives from the layer above.

## 1. Forward

$$Z^{(l)} = A^{(l-1)}W^{(l)} + \mathbf{1}\,b^{(l)}, \qquad A^{(l)} = \max(0, Z^{(l)}), \qquad P = \mathrm{softmax}(Z^{(L)})$$

The loss is cross-entropy with label smoothing $\varepsilon = 0.02$:

$$L = -\frac1n\sum_{i=1}^{n}\sum_{k=1}^{K} T_{ik}\log P_{ik}, \qquad T_{ik} = (1-\varepsilon)\,[k=y_i] + \frac{\varepsilon}{K}$$

## 2. Softmax and cross-entropy

Taken apart, softmax has a full Jacobian. Taken together with the logarithm, almost everything cancels:

$$\log P_{ik} = Z_{ik} - \log\sum_j e^{Z_{ij}} \quad\Longrightarrow\quad \frac{\partial \log P_{ik}}{\partial Z_{im}} = [k=m] - P_{im}$$

$$\frac{\partial L}{\partial Z_{im}} = -\frac1n\sum_k T_{ik}\big([k=m] - P_{im}\big) = \frac1n\Big(P_{im}\underbrace{\sum_k T_{ik}}_{=1} - T_{im}\Big) = \frac{P_{im}-T_{im}}{n}$$

Prediction minus target: this is the `G` that starts the backward pass (`inksum/loss.py`).

## 3. Dense layer

For $Y = XW + \mathbf 1 b$, the entry $W_{ab}$ only affects column $b$ of $Y$, with $\partial Y_{ib}/\partial W_{ab} = X_{ia}$. Hence

$$\frac{\partial L}{\partial W_{ab}} = \sum_{i,j} G_{ij}\frac{\partial Y_{ij}}{\partial W_{ab}} = \sum_i G_{ib}X_{ia} = (X^{\top}G)_{ab}$$

$$\frac{\partial L}{\partial b} = \mathbf 1^{\top}G, \qquad \frac{\partial L}{\partial X} = G\,W^{\top}$$

The shapes are a useful check: $X^\top G$ is $(n_{in}\times n)(n\times n_{out})$, the shape of $W$. These are three lines in `inksum/layers.py`.

## 4. ReLU and dropout

$$\frac{\partial L}{\partial X} = G \odot [X>0]$$

ReLU has no derivative at 0; the code uses 0 there. Dropout multiplies by a random mask and divides by the probability of keeping a unit, so that the expected value does not change and nothing needs rescaling at test time:

$$\mathbb E\left[\frac{m}{1-p}\,x\right] = \frac{(1-p)\,x}{1-p} = x, \qquad m\sim\mathrm{Bernoulli}(1-p)$$

## 5. Initial weights

For a layer fed by a ReLU, with weights symmetric about zero:

$$\mathrm{Var}(z) = n_{in}\,\mathrm{Var}(w)\,\mathbb E[a^2], \quad \mathbb E[a^2]=\tfrac12\mathrm{Var}(z_{prev}) \;\Longrightarrow\; \mathrm{Var}(w)=\frac{2}{n_{in}}$$

With this variance the signal neither dies out nor explodes from layer to layer (He et al., 2015).

## 6. Is the derivative right?

$$\frac{f(\theta+h)-f(\theta-h)}{2h} = f'(\theta) + \frac{h^2}{6}f'''(\theta) + O(h^4)$$

Central differences have an error of order $h^2$, one-sided ones of order $h$. The tests use $h = 10^{-6}$ in 64-bit arithmetic, where truncation and rounding errors are both tiny, and require a relative error below $10^{-7}$ for every weight, bias and input.

## 7. Adam

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad \theta_t=\theta_{t-1}-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}$$

The divisions by $1-\beta^t$ are there because $m_0 = 0$ pulls the first averages towards zero. For a gradient with a steady mean:

$$\mathbb E[m_t] = (1-\beta_1)\sum_{s=1}^{t}\beta_1^{t-s}\,\mathbb E[g] = (1-\beta_1^t)\,\mathbb E[g]$$

## 8. Which pixels argued for the answer?

Backpropagation does not have to stop at the weights. Continuing to the input gives the blue and red pixels on the page:

$$e = x \odot \nabla_x\Big(z_c - \frac1K\sum_k z_k\Big)$$

This is a first-order explanation: it says how the score reacts near this drawing, not why in a human sense.

## 9. Reading a valid expression

Let $P_t(c)$ be the probability of symbol $c$ at position $t$. The state $s$ records what came before (start, operator, digit, closing bracket) and how many brackets are open, and $\delta$ is the grammar's transition. The best valid reading solves

$$V_t(s') = \max_{s,\,c\,:\,\delta(s,c)=s'} \big[V_{t-1}(s) + \log P_t(c)\big]$$

and must end after a digit or a closing bracket with no bracket open. Trying every reading would take $16^n$ steps; this takes time proportional to $n$ times the number of states. Symbols below a probability of 0.004 are not considered, so the grammar can settle a doubt but cannot invent a symbol the network rules out.
