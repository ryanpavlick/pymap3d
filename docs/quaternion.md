A quaternion \(q = (w, x, y, z)\) with length 1 is the same rotation as the matrices of `pymap3d.body`.
From yaw \(\psi\), pitch \(\theta\) and roll \(\phi\), body axes to north, east, down is

$$\begin{aligned}
w &= \cos\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \cos\tfrac{\psi}{2} + \sin\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \sin\tfrac{\psi}{2} \\
x &= \sin\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \cos\tfrac{\psi}{2} - \cos\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \sin\tfrac{\psi}{2} \\
y &= \cos\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \cos\tfrac{\psi}{2} + \sin\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \sin\tfrac{\psi}{2} \\
z &= \cos\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \sin\tfrac{\psi}{2} - \sin\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \cos\tfrac{\psi}{2}
\end{aligned}$$

The opposite rotation is \((w, -x, -y, -z)\).

The product \(q_1 q_2\) is the rotation \(q_2\) followed by \(q_1\):

$$\begin{aligned}
w &= w_1 w_2 - x_1 x_2 - y_1 y_2 - z_1 z_2 \\
x &= w_1 x_2 + x_1 w_2 + y_1 z_2 - z_1 y_2 \\
y &= w_1 y_2 - x_1 z_2 + y_1 w_2 + z_1 x_2 \\
z &= w_1 z_2 + x_1 y_2 - y_1 x_2 + z_1 w_2
\end{aligned}$$

A vector \(\mathbf{v}\) is rotated as \(q \mathbf{v} q^{-1}\). With \(\mathbf{u} = (x, y, z)\) and a length of 1, that is

$$\mathbf{v}' = \mathbf{v} + 2 w (\mathbf{u} \times \mathbf{v}) + 2 \mathbf{u} \times (\mathbf{u} \times \mathbf{v})$$

The part \(t\) of the turn from \(q_1\) to \(q_2\), which are an angle \(\Omega\) apart, is

$$q = \frac{\sin((1 - t) \Omega)}{\sin \Omega} q_1 + \frac{\sin(t \Omega)}{\sin \Omega} q_2$$
