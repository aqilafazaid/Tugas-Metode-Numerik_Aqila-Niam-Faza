import numpy as np

def F(vec):
    """Vektor fungsi [f1, f2]."""
    x, y = vec[0, 0], vec[1, 0]
    f1 = x**2 + x*y - 10
    f2 = y + 3*x*y**2 - 57
    return np.array([[f1], [f2]])

def jacobian_initial(x, y):
    """Menghitung Jacobian hanya untuk tebakan awal."""
    df1_dx = 2*x + y
    df1_dy = x
    df2_dx = 3*y**2
    df2_dy = 1 + 6*x*y
    return np.array([[df1_dx, df1_dy], [df2_dx, df2_dy]])

def secant_broyden(x0, y0, tol=1e-6, max_iter=100):
    """
    Menyelesaikan sistem persamaan non-linear menggunakan metode Secant (Broyden).
    """
    print("### 4. Metode Secant (Broyden) ###")
    print("---------------------------------------------------------")
    print(" Iterasi |    x_k    |    y_k    |      Norma Galat     ")
    print("---------------------------------------------------------")
    
    x_k = np.array([[x0], [y0]], dtype=float)
    try:
        B_k = np.linalg.inv(jacobian_initial(x0, y0)) # Invers Jacobian awal
    except np.linalg.LinAlgError:
        print("Matriks Jacobian awal singular.")
        return

    F_k = F(x_k)
    for k in range(1, max_iter + 1):
        delta_x = -B_k @ F_k
        x_k_plus_1 = x_k + delta_x
        
        norm_error = np.linalg.norm(delta_x) / np.linalg.norm(x_k_plus_1)
        print(f"   {k:^5} | {x_k_plus_1[0, 0]:^9.7f} | {x_k_plus_1[1, 0]:^9.7f} |      {norm_error:^10.7f}      ")

        if norm_error < tol:
            print("---------------------------------------------------------")
            print(f"Solusi ditemukan setelah {k} iterasi: x = {x_k_plus_1[0, 0]}, y = {x_k_plus_1[1, 0]}")
            return
            
        F_k_plus_1 = F(x_k_plus_1)
        y_diff = F_k_plus_1 - F_k
        
        # Update aproksimasi invers Jacobian (B_k)
        numerator = (delta_x - B_k @ y_diff) @ delta_x.T @ B_k
        denominator = delta_x.T @ B_k @ y_diff
        
        if abs(denominator) > 1e-12:
            B_k += numerator / denominator
            
        x_k, F_k = x_k_plus_1, F_k_plus_1
        
    print("---------------------------------------------------------")
    print(f"Metode tidak konvergen setelah {max_iter} iterasi.")

# --- Eksekusi Kode ---
if __name__ == "__main__":
    secant_broyden(x0=1.5, y0=3.5)