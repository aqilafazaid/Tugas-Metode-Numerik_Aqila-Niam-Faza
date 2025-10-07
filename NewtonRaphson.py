import numpy as np

def f1(x, y):
    return x**2 + x*y - 10

def f2(x, y):
    return y + 3*x*y**2 - 57

def jacobian(x, y):
    """Menghitung matriks Jacobian untuk sistem f1 dan f2."""
    df1_dx = 2*x + y
    df1_dy = x
    df2_dx = 3*y**2
    df2_dy = 1 + 6*x*y
    return np.array([[df1_dx, df1_dy], [df2_dx, df2_dy]])

def newton_raphson(x0, y0, tol=1e-6, max_iter=100):
    """
    Menyelesaikan sistem persamaan non-linear menggunakan metode Newton-Raphson.
    """
    print("### 3. Metode Newton-Raphson ###")
    vec_k = np.array([[x0], [y0]], dtype=float)
    print("---------------------------------------------------------")
    print(" Iterasi |    x_k    |    y_k    |      Norma Galat     ")
    print("---------------------------------------------------------")
    for k in range(1, max_iter + 1):
        x_k, y_k = vec_k[0, 0], vec_k[1, 0]
        f_vec = np.array([[f1(x_k, y_k)], [f2(x_k, y_k)]])
        
        try:
            j_matrix = jacobian(x_k, y_k)
            delta_vec = np.linalg.solve(j_matrix, -f_vec)
        except np.linalg.LinAlgError:
            print("Matriks Jacobian singular. Iterasi dihentikan.")
            return

        vec_k += delta_vec
        norm_error = np.linalg.norm(delta_vec) / np.linalg.norm(vec_k)

        print(f"   {k:^5} | {vec_k[0, 0]:^9.7f} | {vec_k[1, 0]:^9.7f} |      {norm_error:^10.7f}      ")

        if norm_error < tol:
            print("---------------------------------------------------------")
            print(f"Solusi ditemukan setelah {k} iterasi: x = {vec_k[0, 0]}, y = {vec_k[1, 0]}")
            return
            
    print("---------------------------------------------------------")
    print(f"Metode tidak konvergen setelah {max_iter} iterasi.")

# --- Eksekusi Kode ---
if __name__ == "__main__":
    newton_raphson(x0=1.5, y0=3.5)