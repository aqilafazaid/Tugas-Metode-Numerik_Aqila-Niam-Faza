import numpy as np

def g1_B(x, y):
    """Fungsi iterasi untuk x berdasarkan f2."""
    return (57 - y) / (3 * y**2)

def g2_A(x, y):
    """Fungsi iterasi untuk y berdasarkan f1."""
    return (10 - x**2) / x

def fixed_point_jacobi(x0, y0, tol=1e-6, max_iter=100):
    """
    Menyelesaikan sistem persamaan non-linear menggunakan metode Jacobi.
    """
    print("### 1. Metode Iterasi Titik Tetap (Jacobi) ###")
    x_k, y_k = x0, y0
    print("----------------------------------------------------------------------")
    print(" Iterasi |    x_k    |    y_k    | Galat Relatif x | Galat Relatif y ")
    print("----------------------------------------------------------------------")
    for k in range(1, max_iter + 1):
        try:
            x_next = g1_B(x_k, y_k)
            y_next = g2_A(x_k, y_k)
        except ZeroDivisionError:
            print(f"   {k:^5} | Terjadi pembagian dengan nol. Iterasi dihentikan.")
            break

        err_x = abs((x_next - x_k) / x_next) if x_next != 0 else float('inf')
        err_y = abs((y_next - y_k) / y_next) if y_next != 0 else float('inf')

        print(f"   {k:^5} | {x_next:^9.7f} | {y_next:^9.7f} |    {err_x:^10.7f}   |    {err_y:^10.7f}   ")

        if err_x < tol and err_y < tol:
            print("----------------------------------------------------------------------")
            print(f"Solusi ditemukan setelah {k} iterasi: x = {x_next}, y = {y_next}")
            return
        x_k, y_k = x_next, y_next
    print("----------------------------------------------------------------------")
    print(f"Metode tidak konvergen setelah {max_iter} iterasi.")

# --- Eksekusi Kode ---
if __name__ == "__main__":
    fixed_point_jacobi(x0=1.5, y0=3.5)