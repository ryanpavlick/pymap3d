A quaternion \(q = (w, x, y, z)\) with length 1 is the same rotation as the matrices of `pymap3d.body`.
From yaw \(\psi\), pitch \(\theta\) and roll \(\phi\), body axes to north, east, down is

$$\begin{aligned}
w &= \cos\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \cos\tfrac{\psi}{2} + \sin\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \sin\tfrac{\psi}{2} \\
x &= \sin\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \cos\tfrac{\psi}{2} - \cos\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \sin\tfrac{\psi}{2} \\
y &= \cos\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \cos\tfrac{\psi}{2} + \sin\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \sin\tfrac{\psi}{2} \\
z &= \cos\tfrac{\phi}{2} \cos\tfrac{\theta}{2} \sin\tfrac{\psi}{2} - \sin\tfrac{\phi}{2} \sin\tfrac{\theta}{2} \cos\tfrac{\psi}{2}
\end{aligned}$$

The opposite rotation is \((w, -x, -y, -z)\).
