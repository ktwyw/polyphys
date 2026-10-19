"""Elementary Polymer Physics - Week 9 - Example 8: compatibilisers and why block copolymers microphase separate.

Cut a symmetric A-B diblock of N segments at the junction and you get a 50/50 blend of two
homopolymers of N/2, which demixes macroscopically at chi (N/2) = 2, i.e. chi N = 4. Keeping the
covalent bond forbids macroscopic separation: the blocks can only segregate into domains of size ~R_g,
which costs chain stretching, so ordering needs a larger chi N = 10.5 (Leibler). The same junction
makes diblocks surfactants for blends: they sit at the A/B interface, lower gamma and stitch the phases.
Reading: R&C Section 4.7 (problems 4.36-4.40); Hiemenz & Lodge Section 7.7; Bates & Fredrickson, Physics Today 1999.
"""

from polyphys.blends import critical_chi, interfacial_tension, leibler_spinodal

N = 400  # segments of the diblock
print("Cut the diblock in two - same chemistry, different topology:")
print(f"{'system':<40} {'demixing at chi N =':>20} {'chi for N = 400':>16}  structure size")
print(
    f"{'blend of A(N/2) + B(N/2) homopolymers':<40} {critical_chi(N / 2, N / 2) * N:>20.2f} {critical_chi(N / 2, N / 2):>16.4f}  grows without limit"
)
chi_n_s = leibler_spinodal(0.5)
print(f"{'symmetric diblock A(N/2)-b-B(N/2)':<40} {chi_n_s:>20.2f} {chi_n_s / N:>16.4f}  ~ R_g (5-100 nm)")
print("The connected chains must be ~2.6 times more incompatible before they order, because the A and B")
print("halves of each chain are forced to stay within one domain spacing of each other.\n")

# --- diblock as a compatibiliser: how much is needed to cover the interface of a dispersed blend?
v, b, T, chi = 0.17, 0.70, 450.0, 0.0367  # PS/PMMA-like segment volume [nm^3], b [nm], T [K], chi
N_cop = 500  # segments per compatibiliser chain
sigma = 0.05  # junctions per nm^2 at saturation (illustrative, ~ 1 per (4.5 nm)^2)
phi_d = 0.20  # volume fraction of the dispersed phase
gamma0 = interfacial_tension(chi, b, v, T) * 1e3
print(f"Compatibilising a PS/PMMA-like blend (gamma0 = {gamma0:.2f} mN/m, dispersed fraction {phi_d}):")
print(f"diblock of {N_cop} segments, interface coverage {sigma} chains/nm^2 (illustrative saturation value)")
print(f"{'droplet radius':>15} {'interface S/V [1/um]':>21} {'diblock vol. fraction needed':>29}")
for radius_nm in (5000.0, 1000.0, 300.0, 100.0):
    s_over_v = 3.0 * phi_d / radius_nm  # interface area per blend volume [1/nm]
    phi_cop = s_over_v * sigma * N_cop * v  # chains per area x chain volume
    print(f"{radius_nm / 1000:>12.1f} um {s_over_v * 1e3:>21.2f} {phi_cop * 100:>27.2f} %")
print("\nWhat this means: a few weight-% of diblock saturates the interface of sub-micron droplets. The")
print("brush it forms lowers gamma (smaller droplets for the same mixing) and its steric repulsion stops")
print("droplets from coalescing - this is how block or graft copolymers stabilise commercial blends (HIPS, ABS).")
