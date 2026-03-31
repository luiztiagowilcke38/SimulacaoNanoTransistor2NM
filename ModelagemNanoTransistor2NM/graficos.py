import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class Plotagem:
    """
    Módulo para visualização de resultados da simulação do nanotransistor.
    """
    def __init__(self, autor="Luiz Tiago Wilcke"):
        self.autor = autor
        plt.style.use('bmh')

    def plotar_curvas_familias(self, Vds_matriz, Id_matriz, Vgs_labels):
        """
        Gera o gráfico Id x Vds para diferentes tensões de Gate.
        """
        plt.figure(figsize=(10, 6))
        for i, Vgs in enumerate(Vgs_labels):
            plt.plot(Vds_matriz, Id_matriz[i] * 1e6, label=f'Vgs = {Vgs}V', linewidth=2)
            
        plt.title('Família de Curvas $I_d \times V_{ds}$')
        plt.xlabel('$V_{ds}$ (V)')
        plt.ylabel('$I_d$ (µA)')
        plt.legend()
        plt.grid(True)
        plt.savefig('IdVds_Family.png')
        plt.show()

    def plotar_transferencia(self, Vgs_matriz, Id_matriz, Vds_labels):
        """
        Gera o gráfico Id x Vgs em escala linear e logarítmica.
        """
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax2 = ax1.twinx()
        
        for i, Vds in enumerate(Vds_labels):
            ax1.plot(Vgs_matriz, Id_matriz[i] * 1e6, 'b-', label=f'Vds = {Vds}V (Lin)', linewidth=2)
            ax2.plot(Vgs_matriz, Id_matriz[i], 'r--', label=f'Vds = {Vds}V (Log)', linewidth=1.5)
            
        ax1.set_xlabel('$V_{gs}$ (V)')
        ax1.set_ylabel('$I_d$ (µA)', color='b')
        ax2.set_ylabel('$I_d$ (A)', color='r')
        ax2.set_yscale('log')
        
        plt.title('Curvas de Transferência $I_d \times V_{gs}$')
        plt.grid(True, which="both", ls="-")
        plt.savefig('IdVgs_Transfer.png')
        plt.show()

    def heatmap_potencial(self, x, phi_perfil):
        """
        Gera um heatmap do perfil de potencial ao longo do canal usando Plotly.
        """
        fig = go.Figure(data=go.Heatmap(
            z=[phi_perfil],
            x=x*1e9,
            colorscale='Viridis'
        ))
        
        fig.update_layout(
            title='Perfil de Potencial Eletrostático ao longo do Canal (eV)',
            xaxis_title='Posição no Canal (nm)',
            yaxis_title='Corte Transversal'
        )
        fig.show()

    def plotar_dos_transmissao(self, E, dos, T_E):
        """
        Gráfico da DOS e Função de Transmitância.
        """
        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax2 = ax1.twinx()
        
        ax1.plot(E, dos, 'g-', label='DOS', linewidth=2)
        ax2.plot(E, T_E, 'm--', label='Transmitância T(E)', linewidth=2)
        
        ax1.set_xlabel('Energia (eV)')
        ax1.set_ylabel('DOS (a.u.)', color='g')
        ax2.set_ylabel('Transmitância', color='m')
        
        plt.title('Densidade de Estados e Transmitância Quântica')
        plt.grid(True)
        plt.savefig('DOS_Transmission.png')
        plt.show()

    def heatmap_temperatura(self, x, T_perfil):
        """
        Gera o mapa de calor da temperatura no dispositivo.
        """
        plt.figure(figsize=(10, 4))
        plt.plot(x*1e9, T_perfil, 'r', linewidth=2)
        plt.fill_between(x*1e9, 300, T_perfil, color='orange', alpha=0.3)
        plt.title('Perfil Térmico no Canal (Efeito Joule)')
        plt.xlabel('Posição (nm)')
        plt.ylabel('Temperatura (K)')
        plt.grid(True)
        plt.savefig('Thermal_Profile.png')
        plt.show()
