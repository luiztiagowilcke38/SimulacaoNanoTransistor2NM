import numpy as np
from scipy import linalg

# Constantes Físicas (SI)
H_BARRA = 1.0545718e-34  # Constante de Planck reduzida (J.s)
M0 = 9.10938356e-31      # Massa do elétron (kg)
Q = 1.60217663e-19       # Carga elementar (C)
KB = 1.380649e-23        # Constante de Boltzmann (J/K)

class FisicaQuantica:
    """
    Classe para modelagem da física quântica do nanotransistor via NEGF.
    Referência: Datta, S. (2005). Quantum Transport: Atom to Transistor.
    """
    def __init__(self, L_canal=2e-9, m_efetiva=0.19, dx=0.1e-10):
        self.L = L_canal
        self.m_ef = m_efetiva * M0
        self.dx = dx
        self.N = int(L_canal / dx) + 1
        self.x = np.linspace(0, L_canal, self.N)
        
        # Parâmetro de hopping (t) no modelo de massa efetiva discretizado
        # t = hbar^2 / (2 * m_ef * dx^2)
        self.t = (H_BARRA**2) / (2 * self.m_ef * self.dx**2) / Q # t em eV
        
        # Deslocamento de sub-banda (confinamento 2D em fio de 3nm)
        # E = (hbar^2 / 2m) * (2.4048 / R)^2
        R = 1.5e-9
        self.E_sub = (H_BARRA**2 / (2 * self.m_ef)) * (2.4048 / R)**2 / Q
    def construir_hamiltoniano(self, perfil_potencial):
        """
        Constrói o Hamiltoniano 1D tridiagonal.
        H = V + V_sub + T
        """
        diagonal_principal = 2 * self.t * np.ones(self.N) + perfil_potencial + self.E_sub
        diagonal_secundaria = -self.t * np.ones(self.N - 1)
        H = np.diag(diagonal_principal) + np.diag(diagonal_secundaria, k=1) + np.diag(diagonal_secundaria, k=-1)
        return H

    def auto_energia(self, E, potencial_contato):
        """
        Calcula a auto-energia sigma para contatos semi-infinitos.
        Assume contatos balísticos ideais.
        """
        # E_local = E - potencial_contato
        # Resolução da equação de dispersão para o acoplamento
        # ka*dx = acos(1 - (E - V) / (2t)) -> Complexo para tunelamento
        # Sigma = -t * exp(i * ka * dx)
        
        fator = 1 - (E - potencial_contato) / (2 * self.t)
        # Para evitar erros numéricos em energias fora da banda
        if fator > 1:
            ka_dx = 1j * np.arccosh(fator)
        elif fator < -1:
            ka_dx = np.pi + 1j * np.arccosh(-fator)
        else:
            ka_dx = np.arccos(fator)
            
        sigma = -self.t * np.exp(1j * ka_dx)
        return sigma

    def funcao_green_retardada(self, E, H, potencial_source, potencial_drain):
        """
        G^R(E) = [(E + i*eta)*I - H - Sigma_S - Sigma_D]^-1
        """
        eta = 1e-6 # Parâmetro de alargamento (eV)
        Sigma_S = np.zeros((self.N, self.N), dtype=complex)
        Sigma_D = np.zeros((self.N, self.N), dtype=complex)
        
        Sigma_S[0, 0] = self.auto_energia(E, potencial_source)
        Sigma_D[-1, -1] = self.auto_energia(E, potencial_drain)
        
        I = np.eye(self.N)
        matriz_inv = (E + 1j*eta) * I - H - Sigma_S - Sigma_D
        Gr = linalg.inv(matriz_inv)
        return Gr, Sigma_S, Sigma_D

    def calcular_transmitancia(self, E, Gr, Sigma_S, Sigma_D):
        """
        T(E) = Tr[Gamma_S * Gr * Gamma_D * Gr_adj]
        Gamma = i * (Sigma - Sigma_adj)
        """
        Gamma_S = 1j * (Sigma_S - Sigma_S.conj().T)
        Gamma_D = 1j * (Sigma_D - Sigma_D.conj().T)
        
        # T = trace(Gamma_S @ Gr @ Gamma_D @ Gr_H)
        Gr_H = Gr.conj().T
        T_E = np.real(np.trace(Gamma_S @ Gr @ Gamma_D @ Gr_H))
        return max(0, T_E)

    def densidade_de_estados(self, E, Gr):
        """
        DOS(E) = -1/pi * Im(Tr[Gr])
        """
        return -1.0/np.pi * np.imag(np.trace(Gr))

    def calcular_densidade_carga(self, energias, Gr_lista, Vgs, Vds, Ef_source):
        """
        Calcula a densidade de elétrons local n(x) usando G<.
        n(x) = (1/2pi) * integral [diag(Gr * (Gamma_S*fS + Gamma_D*fD) * Ga)] dE
        """
        from scipy import integrate
        
        Ef_drain = Ef_source - Vds
        n_x_E = np.zeros((len(energias), self.N))
        
        for idx, E in enumerate(energias):
            Gr = Gr_lista[idx]
            
            # Recalcular Gamma_S e Gamma_D para cada energia
            Sigma_S_val = self.auto_energia(E, 0.0) # Vs=0
            Sigma_D_val = self.auto_energia(E, Vds)
            
            Gamma_S = np.zeros((self.N, self.N), dtype=complex)
            Gamma_D = np.zeros((self.N, self.N), dtype=complex)
            Gamma_S[0, 0] = 1j * (Sigma_S_val - Sigma_S_val.conj())
            Gamma_D[-1, -1] = 1j * (Sigma_D_val - Sigma_D_val.conj())
            
            fS = 1.0 / (1.0 + np.exp((E - Ef_source) / (KB * 300 / Q)))
            fD = 1.0 / (1.0 + np.exp((E - Ef_drain) / (KB * 300 / Q)))
            
            # G< = i * Gr * (Gamma_S*fS + Gamma_D*fD) * Gr_H
            # Mas como queremos diag(G<)/i, calculamos diretamente:
            # A_S = Gr * Gamma_S * Gr_H, A_D = Gr * Gamma_D * Gr_H
            Gr_H = Gr.conj().T
            
            # Otimização: Apenas a diagonal
            # A_S_diag = np.sum(np.abs(Gr[:, [0]])**2, axis=1) * Gamma_S[0,0].real
            # A_D_diag = np.sum(np.abs(Gr[:, [-1]])**2, axis=1) * Gamma_D[-1,-1].real
            
            A_S_diag = np.real(np.diag(Gr @ Gamma_S @ Gr_H))
            A_D_diag = np.real(np.diag(Gr @ Gamma_D @ Gr_H))
            
            n_x_E[idx, :] = (A_S_diag * fS + A_D_diag * fD) / (2 * np.pi)
            
        # Integração sobre a energia (dE)
        n_1d = integrate.simpson(n_x_E, energias, axis=0) # elétrons/m
        
        # Conversão para densidade volumétrica (m^-3)
        area_fio = np.pi * (1.5e-9)**2 # Diâmetro 3nm -> R=1.5nm
        n_3d = n_1d / area_fio
        
        return n_3d
