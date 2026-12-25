"""Data loading, features, stepwise regression, PLS and the NumPy PINN, taken from dam_model_prediction.ipynb.

Only change to the notebook code: training messages can be switched off (PINN.verbose).
"""
import struct
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression

EXCEL_EPOCH = datetime(1899, 12, 30)

def read_ole_stream(filename):
    """Read OLE2 compound document and extract Workbook stream"""
    with open(filename, 'rb') as f: data = f.read()
    ss = 2 ** struct.unpack_from('<H', data, 30)[0]
    nf = struct.unpack_from('<I', data, 44)[0]
    fat_secs = [struct.unpack_from('<I',data,76+i*4)[0] for i in range(min(nf,109))
                if struct.unpack_from('<I',data,76+i*4)[0] < 0xFFFFFFFC]
    fat = []
    for s in fat_secs:
        for i in range(ss//4): fat.append(struct.unpack_from('<I',data,(s+1)*ss+i*4)[0])
    def chain(start, size=None):
        r,s,v = b'',start,set()
        while s<0xFFFFFFFE and s not in v and s<len(fat):
            v.add(s); r+=data[(s+1)*ss:(s+2)*ss]; s=fat[s]
        return r[:size] if size else r
    dd = chain(struct.unpack_from('<I',data,48)[0])
    for i in range(len(dd)//128):
        e=dd[i*128:(i+1)*128]; nl=struct.unpack_from('<H',e,64)[0]
        if nl>0:
            nm=e[:nl-2].decode('utf-16-le','ignore').lower()
            if nm in ('workbook','book') and e[66]==2:
                return chain(struct.unpack_from('<I',e,116)[0], struct.unpack_from('<I',e,120)[0])

def decode_rk(rk):
    fX100=bool(rk&1); fInt=bool(rk&2)
    if fInt:
        val=float(rk>>2)
        if rk&0x80000000: val=float((rk>>2)|0xC0000000)-(1<<32)+(1<<2)
    else:
        b=struct.pack('>I',rk&0xFFFFFFFC)+b'\x00\x00\x00\x00'
        val=struct.unpack('>d',b)[0]
    if fX100: val/=100
    return val

def parse_sheet(wb):
    pos=0; sst=[]; xf_list=[]; cells={}
    while pos<len(wb)-4:
        rt=struct.unpack_from('<H',wb,pos)[0]
        rl=struct.unpack_from('<H',wb,pos+2)[0]
        rd=wb[pos+4:pos+4+rl]
        if rt==0x00E0 and len(rd)>=4: xf_list.append(struct.unpack_from('<H',rd,2)[0])
        elif rt==0x00FC and len(rd)>=8:
            n=struct.unpack_from('<I',rd,4)[0]; sp=8
            for _ in range(n):
                if sp+3>len(rd): break
                cc=struct.unpack_from('<H',rd,sp)[0]; fl=rd[sp+2]; sp+=3
                if fl&4: sp+=2+struct.unpack_from('<H',rd,sp)[0]*4
                if fl&8: sp+=4+struct.unpack_from('<I',rd,sp)[0]
                if fl&1: s=rd[sp:sp+cc*2].decode('utf-16-le','ignore'); sp+=cc*2
                else: s=rd[sp:sp+cc].decode('latin-1','ignore'); sp+=cc
                sst.append(s)
        elif rt==0x00BD and len(rd)>=6:
            row=struct.unpack_from('<H',rd,0)[0]; cf=struct.unpack_from('<H',rd,2)[0]
            for i in range((rl-6)//6):
                xf=struct.unpack_from('<H',rd,4+i*6)[0]; rk=struct.unpack_from('<I',rd,4+i*6+2)[0]
                val=decode_rk(rk); fi=xf_list[xf] if xf<len(xf_list) else 0
                if 14<=fi<=22 or 45<=fi<=47: val=EXCEL_EPOCH+timedelta(days=val)
                cells[(row,cf+i)]=val
        elif rt==0x0203 and len(rd)>=14:
            row=struct.unpack_from('<H',rd,0)[0]; col=struct.unpack_from('<H',rd,2)[0]
            xf=struct.unpack_from('<H',rd,4)[0]; val=struct.unpack_from('<d',rd,6)[0]
            fi=xf_list[xf] if xf<len(xf_list) else 0
            if 14<=fi<=22 or 45<=fi<=47: val=EXCEL_EPOCH+timedelta(days=val)
            cells[(row,col)]=val
        elif rt==0x00FD and len(rd)>=8:
            row=struct.unpack_from('<H',rd,0)[0]; col=struct.unpack_from('<H',rd,2)[0]
            si=struct.unpack_from('<I',rd,6)[0]
            if si<len(sst): cells[(row,col)]=sst[si]
        pos+=4+rl
    if not cells: return pd.DataFrame()
    mr=max(r for r,c in cells)+1; mc=max(c for r,c in cells)+1
    arr=[[cells.get((r,c),np.nan) for c in range(mc)] for r in range(mr)]
    df=pd.DataFrame(arr)
    h0=df.iloc[0]
    if any(isinstance(v,str) and len(str(v))>0 for v in h0):
        df.columns=[str(v) if isinstance(v,str) else f'col{i}' for i,v in enumerate(h0)]
        df=df.iloc[1:].reset_index(drop=True)
    return df

def load_xls(path):
    wb = read_ole_stream(path)
    df = parse_sheet(wb)
    df.columns = ['date','value']
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).sort_values('date').reset_index(drop=True)
    return df


def build_dataset(disp_df, temp_df, H_df, h_df):
    """Merge all inputs and build feature matrix following Eq.(8) of the paper"""
    # Common date reference
    ref_date = disp_df['date'].min()

    # Interpolate water levels (sparse) to daily
    all_dates = pd.date_range(disp_df['date'].min(), disp_df['date'].max(), freq='D')

    H_interp = pd.Series(H_df['value'].values, index=H_df['date']).reindex(all_dates).interpolate('linear')
    h_interp = pd.Series(h_df['value'].values, index=h_df['date']).reindex(all_dates).interpolate('linear').bfill()
    T_interp = pd.Series(temp_df['value'].values, index=temp_df['date']).reindex(all_dates).interpolate('linear')
    Y_interp = pd.Series(disp_df['value'].values, index=disp_df['date']).reindex(all_dates)

    df = pd.DataFrame({
        'date': all_dates,
        'H': H_interp.values,
        'h': h_interp.values,
        'T': T_interp.values,
        'y': Y_interp.values
    }).dropna()

    # Days since start
    df['t'] = (df['date'] - ref_date).dt.days.values.astype(float)
    # Cumulative days from dam construction reference (Jan 1, 2006)
    t_ref = datetime(2006, 1, 1)
    df['t_abs'] = (df['date'] - t_ref).dt.days.values.astype(float)

    # Hydraulic features (Eq. 5)
    for i in range(1, 4):
        df[f'H{i}'] = df['H'] ** i
        df[f'h{i}'] = df['h'] ** i

    # Temperature features (Eq. 6)
    df['sin_t'] = np.sin(2 * np.pi * df['t_abs'] / 365)
    df['cos_t'] = np.cos(2 * np.pi * df['t_abs'] / 365)

    # Aging features (Eq. 7) — theta = t/100
    df['theta'] = df['t_abs'] / 100
    df['theta_lin'] = df['theta']
    df['theta_log'] = np.log(df['theta'] + 1e-6)

    return df.reset_index(drop=True)


def stepwise_regression(X, y, feature_names, threshold_in=0.05):
    """F-test based stepwise regression"""
    from scipy import stats
    included = []
    while True:
        changed = False
        excluded = [f for f in feature_names if f not in included]
        best_pval = threshold_in
        best_feat = None
        for feat in excluded:
            test = included + [feat]
            model = LinearRegression().fit(X[test].values, y)
            y_pred = model.predict(X[test].values)
            n, k = len(y), len(test)
            sse = np.sum((y - y_pred)**2)
            sst = np.sum((y - y.mean())**2)
            mse = sse / max(n - k - 1, 1)
            # F-test for new variable
            if len(included) > 0:
                model0 = LinearRegression().fit(X[included].values, y)
                sse0 = np.sum((y - model0.predict(X[included].values))**2)
                F = (sse0 - sse) / mse
            else:
                F = (sst - sse) / mse
            pval = 1 - stats.f.cdf(F, 1, max(n-k-1,1))
            if pval < best_pval:
                best_pval, best_feat = pval, feat
        if best_feat:
            included.append(best_feat)
            changed = True
        if not changed: break
    model = LinearRegression().fit(X[included].values, y)
    return model, included


def fit_pls(X_train, y_train, X_test, n_components=3):
    pls = PLSRegression(n_components=n_components, max_iter=1000)
    pls.fit(X_train, y_train)
    return pls, pls.predict(X_train).ravel(), pls.predict(X_test).ravel()


class PINN:
    verbose = False

    """
    Physics-Informed Neural Network for dam deformation prediction.

    Architecture: Fully connected network with tanh activations.
    Physics constraint: Displacement = Hydraulic + Temperature + Aging components

    Loss = L_data + lambda * L_physics

    Physical equations embedded as soft constraints:
    - delta_H = sum(a1i*H^i + a2i*h^i) for i=1,2,3  [Eq. 5]
    - delta_T = b1*sin(2pi*t/365) + b2*cos(2pi*t/365)  [Eq. 6]
    - delta_theta = c1*theta + c2*ln(theta)  [Eq. 7]
    - delta = delta_H + delta_T + delta_theta  [Eq. 8]
    """

    def __init__(self, input_dim, hidden_dims=[64, 64, 32], lr=0.001, lambda_phys=0.1, epochs=2000):
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.lambda_phys = lambda_phys
        self.epochs = epochs
        self.loss_history = []
        self._init_weights()

    def _init_weights(self):
        dims = [self.input_dim] + self.hidden_dims + [1]
        self.W = []
        self.b = []
        for i in range(len(dims)-1):
            # Xavier initialization
            scale = np.sqrt(2.0 / (dims[i] + dims[i+1]))
            self.W.append(np.random.randn(dims[i], dims[i+1]) * scale)
            self.b.append(np.zeros(dims[i+1]))
        # Physics branch weights (linear layer for each component)
        # Hydraulic: 6 inputs (H1,H2,H3,h1,h2,h3) -> 1 output
        self.W_H = np.random.randn(6, 1) * 0.01
        # Temperature: 2 inputs (sin_t, cos_t) -> 1 output
        self.W_T = np.random.randn(2, 1) * 0.01
        # Aging: 2 inputs (theta, log_theta) -> 1 output
        self.W_A = np.random.randn(2, 1) * 0.01
        # Adam optimizer states
        self.m_W = [np.zeros_like(w) for w in self.W]
        self.v_W = [np.zeros_like(w) for w in self.W]
        self.m_b = [np.zeros_like(b) for b in self.b]
        self.v_b = [np.zeros_like(b) for b in self.b]

    def _tanh(self, x): return np.tanh(x)
    def _tanh_grad(self, x): return 1 - np.tanh(x)**2

    def forward(self, X):
        """Forward pass through main network"""
        self.activations = [X]
        self.preactivations = []
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            self.preactivations.append(z)
            if i < len(self.W) - 1:
                a = self._tanh(z)
            else:
                a = z  # linear output layer
            self.activations.append(a)
        return a

    def physics_predict(self, X_H, X_T, X_A):
        """Predict each physical component using linear physics layers"""
        delta_H = X_H @ self.W_H
        delta_T = X_T @ self.W_T
        delta_A = X_A @ self.W_A
        return delta_H, delta_T, delta_A

    def compute_loss(self, X, y, X_H, X_T, X_A):
        """Compute total loss = data loss + physics-informed loss"""
        # Main network prediction
        y_pred = self.forward(X)
        y = y.reshape(-1, 1)

        # Data loss (MSE)
        L_data = np.mean((y_pred - y)**2)

        # Physics prediction
        dH, dT, dA = self.physics_predict(X_H, X_T, X_A)
        y_phys = dH + dT + dA

        # Physics loss: network output should match sum of physical components
        L_phys = np.mean((y_pred - y_phys)**2)

        # Component regularization: physics should predict well
        L_comp = np.mean((y_phys - y)**2)

        total = L_data + self.lambda_phys * (L_phys + 0.1 * L_comp)
        return total, L_data, L_phys, y_pred.ravel()

    def backward(self, X, y, X_H, X_T, X_A):
        """Backpropagation"""
        n = len(y)
        y = y.reshape(-1, 1)
        y_pred = self.activations[-1]

        # Physics terms
        dH = X_H @ self.W_H
        dT = X_T @ self.W_T
        dA = X_A @ self.W_A
        y_phys = dH + dT + dA

        # Gradient of data loss
        dL_data = 2 * (y_pred - y) / n

        # Gradient of physics loss (y_pred - y_phys)
        dL_phys = 2 * self.lambda_phys * (y_pred - y_phys) / n

        # Total gradient at output
        delta = dL_data + dL_phys

        # Backprop through main network
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)

        for i in range(len(self.W)-1, -1, -1):
            grads_W[i] = self.activations[i].T @ delta
            grads_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * self._tanh_grad(self.preactivations[i-1])

        # Gradients for physics branch weights
        # d(L_phys)/d(W_H): d/dW_H of |y_pred - X_H*W_H - X_T*W_T - X_A*W_A|^2
        phys_resid = y_phys - y_pred  # gradient goes the other way for physics params
        dL_phys_comp = 2 * self.lambda_phys * phys_resid / n
        dL_comp = 0.2 * self.lambda_phys * 2 * (y_phys - y) / n

        grad_phys = dL_phys_comp + dL_comp
        grad_W_H = X_H.T @ grad_phys
        grad_W_T = X_T.T @ grad_phys
        grad_W_A = X_A.T @ grad_phys

        return grads_W, grads_b, grad_W_H, grad_W_T, grad_W_A

    def adam_update(self, grads_W, grads_b, gWH, gWT, gWA, t):
        """Adam optimizer update"""
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i in range(len(self.W)):
            self.m_W[i] = beta1*self.m_W[i] + (1-beta1)*grads_W[i]
            self.v_W[i] = beta2*self.v_W[i] + (1-beta2)*grads_W[i]**2
            mh = self.m_W[i]/(1-beta1**t)
            vh = self.v_W[i]/(1-beta2**t)
            self.W[i] -= self.lr * mh / (np.sqrt(vh) + eps)

            self.m_b[i] = beta1*self.m_b[i] + (1-beta1)*grads_b[i]
            self.v_b[i] = beta2*self.v_b[i] + (1-beta2)*grads_b[i]**2
            mh = self.m_b[i]/(1-beta1**t)
            vh = self.v_b[i]/(1-beta2**t)
            self.b[i] -= self.lr * mh / (np.sqrt(vh) + eps)

        # Update physics weights (simple SGD for stability)
        self.W_H -= self.lr * gWH
        self.W_T -= self.lr * gWT
        self.W_A -= self.lr * gWA

    def fit(self, X, y, X_H, X_T, X_A, X_val=None, y_val=None, X_H_v=None, X_T_v=None, X_A_v=None):
        """Train PINN"""
        if self.verbose: print(f"Training PINN: {self.epochs} epochs, lambda_phys={self.lambda_phys}")
        # Normalize inputs
        self.X_mean = X.mean(0); self.X_std = X.std(0) + 1e-8
        self.y_mean = y.mean(); self.y_std = y.std() + 1e-8
        Xn = (X - self.X_mean) / self.X_std
        yn = (y - self.y_mean) / self.y_std

        X_H_n = (X_H - X_H.mean(0)) / (X_H.std(0)+1e-8)
        X_T_n = (X_T - X_T.mean(0)) / (X_T.std(0)+1e-8)
        X_A_n = (X_A - X_A.mean(0)) / (X_A.std(0)+1e-8)

        batch_size = min(512, len(Xn))

        for ep in range(1, self.epochs+1):
            # Mini-batch
            idx = np.random.permutation(len(Xn))[:batch_size]
            Xb, yb = Xn[idx], yn[idx]
            X_Hb, X_Tb, X_Ab = X_H_n[idx], X_T_n[idx], X_A_n[idx]

            self.forward(Xb)
            gW, gb, gWH, gWT, gWA = self.backward(Xb, yb, X_Hb, X_Tb, X_Ab)
            self.adam_update(gW, gb, gWH, gWT, gWA, ep)

            if ep % 200 == 0:
                loss, L_d, L_p, _ = self.compute_loss(Xn, yn, X_H_n, X_T_n, X_A_n)
                self.loss_history.append(loss)
                if self.verbose: print(f"  Epoch {ep:4d}: loss={loss:.5f} (data={L_d:.5f}, phys={L_p:.5f})")

        return self

    def predict(self, X):
        Xn = (X - self.X_mean) / self.X_std
        y_pred_n = self.forward(Xn).ravel()
        return y_pred_n * self.y_std + self.y_mean

    def get_components(self, X_H, X_T, X_A):
        """Extract physical components"""
        X_H_n = (X_H - X_H.mean(0)) / (X_H.std(0)+1e-8)
        X_T_n = (X_T - X_T.mean(0)) / (X_T.std(0)+1e-8)
        X_A_n = (X_A - X_A.mean(0)) / (X_A.std(0)+1e-8)
        dH, dT, dA = self.physics_predict(X_H_n, X_T_n, X_A_n)
        return dH.ravel(), dT.ravel(), dA.ravel()
