import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import threading
import matplotlib.pyplot as plt
import os
from cbir_system import CBIRSystem

class CBIRApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('VisionAI - CBIR System')
        self.geometry('1000x650')
        
        # Palette de couleurs moderne et élégante
        self.colors = { 'primary': '#2C3E50','primary_light': '#34495E', 
            'accent': "#C74B3B", 'accent_light': '#EC7063', 'secondary': "#57A0D0",      
            'background': '#ECF0F1','card_bg': '#FFFFFF','text_primary': '#2C3E50',   
            'text_secondary': '#7F8C8D','success': '#27AE60','border': '#BDC3C7'          
        }

        self.cbir = CBIRSystem('descripteurs.json')
        self._setup_variables()
        self._build_ui()

    def _setup_variables(self):
        self.bins_var = tk.IntVar(value=16)
        self.colorspace_var = tk.StringVar(value='RGB')
        self.distance_var = tk.StringVar(value='intersection')
        self.dataset_path = tk.StringVar(value='dataset')
        self.top_k_var = tk.IntVar(value=8)
        self.query_path = None
        self.results = []

    def _build_ui(self):
        self.configure(bg=self.colors['background'])
        self._setup_styles()
        self._create_layout()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configuration des styles
        style.configure('TFrame', background=self.colors['background'])
        style.configure('Card.TFrame', background=self.colors['card_bg'], relief='flat', borderwidth=0)
        
        # Labels
        style.configure('Title.TLabel', background=self.colors['card_bg'], 
                       foreground=self.colors['text_primary'], font=('Segoe UI', 11, 'bold'))
        style.configure('Subtitle.TLabel', background=self.colors['card_bg'], 
                       foreground=self.colors['text_secondary'], font=('Segoe UI', 9))
        
        # Boutons
        style.configure('Primary.TButton', background=self.colors['primary'], 
                       foreground='white', font=('Segoe UI', 9, 'bold'),
                       borderwidth=0, focuscolor='none')
        style.map('Primary.TButton',
                 background=[('active', self.colors['primary_light'])])
        
        style.configure('Accent.TButton', background=self.colors['accent'], 
                       foreground='white', font=('Segoe UI', 9, 'bold'))
        style.map('Accent.TButton',
                 background=[('active', self.colors['accent_light'])])
        
        style.configure('Secondary.TButton', background=self.colors['secondary'], 
                       foreground='white', font=('Segoe UI', 9, 'bold'))
        
        # Entrées
        style.configure('Modern.TEntry', fieldbackground='white', 
                       foreground=self.colors['text_primary'], bordercolor=self.colors['border'])

    def _create_layout(self):
        # Header minimaliste
        header_frame = tk.Frame(self, bg=self.colors['primary'], height=60)
        header_frame.pack(fill='x', pady=(0, 5))
        header_frame.pack_propagate(False)
        
        tk.Label(header_frame, text="VisionAI", bg=self.colors['primary'], fg='white',
                font=('Segoe UI', 16, 'bold')).pack(side='left', padx=20)
        
        tk.Label(header_frame, text="Recherche d'Images par le Contenu", 
                bg=self.colors['primary'], fg='white', font=('Segoe UI', 11)).pack(side='left')
        
        # Container principal
        main_container = tk.Frame(self, bg=self.colors['background'])
        main_container.pack(fill='both', expand=True, padx=15, pady=10)
        
        # Sidebar
        self._create_sidebar(main_container)
        
        # Content Area
        self._create_content_area(main_container)

    def _create_sidebar(self, parent):
        sidebar = ttk.Frame(parent, style='Card.TFrame', width=250)
        sidebar.pack(side='left', fill='y', padx=(0, 10))
        sidebar.pack_propagate(False)
        
        # Configuration
        config_frame = ttk.Frame(sidebar, style='Card.TFrame')
        config_frame.pack(fill='x', padx=15, pady=15)
        
        ttk.Label(config_frame, text="Configuration", style='Title.TLabel').pack(anchor='w', pady=(0, 10))
        
        # Dataset
        ttk.Label(config_frame, text="Dossier dataset", style='Subtitle.TLabel').pack(anchor='w')
        ttk.Entry(config_frame, textvariable=self.dataset_path, style='Modern.TEntry').pack(fill='x', pady=(2, 10))
        ttk.Button(config_frame, text="Indexer Dataset", command=self._index_dataset, 
                  style='Secondary.TButton').pack(fill='x', pady=(0, 15))
        
        # Paramètres
        params = [
            ("Bins", self.bins_var, 'Spinbox', {'from_': 8, 'to': 64, 'increment': 8}),
            ("Espace couleur", self.colorspace_var, 'Combobox', {'values': ['RGB', 'HSV', 'LAB'], 'state': 'readonly'}),
            ("Distance", self.distance_var, 'Combobox', {'values': ['intersection', 'euclidean', 'chi2', 'correlation'], 'state': 'readonly'}),
            ("Nombre résultats", self.top_k_var, 'Spinbox', {'from_': 1, 'to': 20})
        ]
        
        for label, var, widget_type, options in params:
            ttk.Label(config_frame, text=label, style='Subtitle.TLabel').pack(anchor='w', pady=(5, 2))
            if widget_type == 'Spinbox':
                ttk.Spinbox(config_frame, textvariable=var, **options, width=20).pack(fill='x', pady=(0, 10))
            else:
                ttk.Combobox(config_frame, textvariable=var, **options, width=20).pack(fill='x', pady=(0, 10))
        
        # Actions
        actions_frame = ttk.Frame(sidebar, style='Card.TFrame')
        actions_frame.pack(fill='x', padx=15, pady=10)
        
        ttk.Button(actions_frame, text="Charger Image", command=self._load_query, 
                  style='Primary.TButton').pack(fill='x', pady=3)
        ttk.Button(actions_frame, text="Rechercher", command=self._search, 
                  style='Accent.TButton').pack(fill='x', pady=3)
        ttk.Button(actions_frame, text="Voir Histogrammes", command=self._show_histograms).pack(fill='x', pady=3)
        ttk.Button(actions_frame, text="Comparer Résultats", command=self._show_comparison).pack(fill='x', pady=3)

    def _create_content_area(self, parent):
        content_frame = ttk.Frame(parent, style='Card.TFrame')
        content_frame.pack(side='left', fill='both', expand=True)
        
        # Image requête
        query_frame = ttk.Frame(content_frame, style='Card.TFrame')
        query_frame.pack(fill='x', padx=15, pady=15)
        
        ttk.Label(query_frame, text="Image Requête", style='Title.TLabel').pack(anchor='w')
        
        self.query_canvas = tk.Canvas(query_frame, bg='white', width=150, height=100,
                                    highlightbackground=self.colors['border'], highlightthickness=1)
        self.query_canvas.pack(pady=10)

        self.query_canvas.create_text(75, 50 , text='Aucune image chargée',
                                    fill=self.colors['text_secondary'], font=('Segoe UI', 10))
        
        self.query_info_label = ttk.Label(query_frame, text="", style='Subtitle.TLabel')
        self.query_info_label.pack(anchor='w')
        
        # Résultats
        results_frame = ttk.Frame(content_frame, style='Card.TFrame')
        results_frame.pack(fill='both', expand=True, padx=15, pady=(0, 15))
        
        ttk.Label(results_frame, text="Résultats", style='Title.TLabel').pack(anchor='w', pady=(0, 10))
        
        # Zone scrollable pour les résultats
        results_container = tk.Frame(results_frame, bg=self.colors['card_bg'])
        results_container.pack(fill='both', expand=True)
        
        self.results_canvas = tk.Canvas(results_container, bg=self.colors['card_bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(results_container, orient="vertical", command=self.results_canvas.yview)
        
        self.scrollable_frame = ttk.Frame(self.results_canvas, style='Card.TFrame')
        self.scrollable_frame.bind("<Configure>", lambda e: self.results_canvas.configure(scrollregion=self.results_canvas.bbox("all")))
        
        self.results_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.results_canvas.configure(yscrollcommand=scrollbar.set)
        
        self.results_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.results_frame = ttk.Frame(self.scrollable_frame, style='Card.TFrame')
        self.results_frame.pack(fill='both', expand=True, padx=5, pady=5)

    def _index_dataset(self):
        dataset = self.dataset_path.get()
        if not os.path.isdir(dataset):
            messagebox.showerror('Erreur', 'Dataset introuvable')
            return
        
        progress_window = self._create_progress_window("Indexation...")
        
        def job():
            try:
                self.cbir.build_index(dataset, bins=self.bins_var.get(), 
                                    color_space=self.colorspace_var.get(), save=True)
                self.after(0, lambda: messagebox.showinfo('Succès', 
                        f'Indexation terminée ({len(self.cbir.descriptors)} images)'))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror('Erreur', str(e)))
            finally:
                self.after(0, progress_window.destroy)
        
        threading.Thread(target=job, daemon=True).start()

    def _create_progress_window(self, title):
        window = tk.Toplevel(self)
        window.title(title)
        window.geometry("250x60")
        window.transient(self)
        window.grab_set()
        
        ttk.Label(window, text=title).pack(pady=5)
        progress = ttk.Progressbar(window, mode='indeterminate')
        progress.pack(fill='x', padx=20, pady=5)
        progress.start()
        return window

    def _load_query(self):
        path = filedialog.askopenfilename(
            filetypes=[('Images', '*.png;*.jpg;*.jpeg;*.bmp')]
        )
        if not path:
            return
            
        self.query_path = path
        img = Image.open(path)
        
        # Redimensionner pour l'affichage
        img.thumbnail((150,100), Image.Resampling.LANCZOS)
        
        # Centrer l'image
        self.query_canvas.delete("all")
        x_offset = (150 - img.width) // 2
        y_offset = (100 - img.height) //2
        
        self.tkquery = ImageTk.PhotoImage(img)
        self.query_canvas.create_image(x_offset, y_offset, anchor='nw', image=self.tkquery)
        
        # Informations
        file_size = os.path.getsize(path) / 1024
        info_text = f"{os.path.basename(path)} • {file_size:.1f} KB • {img.size[0]}x{img.size[1]}"
        self.query_info_label.config(text=info_text)

    def _search(self):
        if not self.query_path:
            messagebox.showerror('Erreur', "Chargez d'abord une image requête.")
            return

        progress_window = self._create_progress_window("Recherche...")

        def job():
            try:
                results = self.cbir.search(
                    self.query_path, 
                    top_k=self.top_k_var.get(),
                    distance=self.distance_var.get(), 
                    bins=self.bins_var.get(), 
                    color_space=self.colorspace_var.get()
                )
                self.results = results
                self.after(0, lambda: self._show_results(results))
                self.after(0, progress_window.destroy)
            except Exception as e:
                self.after(0, lambda: messagebox.showerror('Erreur', str(e)))
                self.after(0, progress_window.destroy)

        threading.Thread(target=job, daemon=True).start()

    def _show_results(self, results):
        for widget in self.results_frame.winfo_children():
            widget.destroy()
        
        if not results:
            ttk.Label(self.results_frame, text="Aucun résultat trouvé", 
                     style='Subtitle.TLabel').pack(pady=20)
            return
            
        cols = 6
        for i, (name, score) in enumerate(results):
            row, col = i // cols, i % cols
            path = os.path.join(self.dataset_path.get(), *name.split('\\'))
            
            try:
                img = Image.open(path)
                img.thumbnail((150, 110), Image.Resampling.LANCZOS)
                tkimg = ImageTk.PhotoImage(img)
                
                # Conteneur résultat
                result_frame = ttk.Frame(self.results_frame, style='Card.TFrame')
                result_frame.grid(row=row*3, column=col, padx=5, pady=5)
                
                # Image avec bordure subtile
                img_canvas = tk.Canvas(result_frame, width=158, height=110, bg='white',
                                     highlightbackground=self.colors['border'], highlightthickness=1)
                img_canvas.pack(pady=(5, 0))
                img_canvas.create_image(5, 5, anchor='nw', image=tkimg)
                img_canvas.image = tkimg
                
                # Informations
                score_text = f"{os.path.basename(name)}\n{score:.4f}"
                info_label = ttk.Label(result_frame, text=score_text, style='Subtitle.TLabel',
                                     justify='center')
                info_label.pack(pady=2)
                
            except Exception as e:
                # Placeholder pour image manquante
                result_frame = ttk.Frame(self.results_frame, style='Card.TFrame')
                result_frame.grid(row=row*2, column=col, padx=5, pady=5)
                
                error_label = ttk.Label(result_frame, 
                                      text=f"❌\n{os.path.basename(name)}",
                                      style='Subtitle.TLabel', justify='center')
                error_label.pack(pady=10)

    def _show_histograms(self):
        if not self.query_path:
            messagebox.showinfo('Info', 'Chargez une image requête.')
            return

        try:
            bins = self.bins_var.get()
            cs = self.colorspace_var.get()
            
            img_reduit = self.cbir.extract_descriptor(self.query_path, bins=bins, color_space=cs)
            img_complet = self.cbir.extract_descriptor(self.query_path, bins=256, color_space=cs)

            fig, axes = plt.subplots(2, 2, figsize=(10, 6))
            fig.suptitle(f"Histogrammes - {os.path.basename(self.query_path)}")
            
            # Image originale
            img_originale = Image.open(self.query_path)
            axes[0, 0].imshow(img_originale)
            axes[0, 0].set_title("Image originale")
            axes[0, 0].axis('off')
            
            # Histogramme complet
            axes[0, 1].set_title("Histogramme complet")
            for ch in range(3):
                start = ch * 256
                end = (ch + 1) * 256
                axes[0, 1].plot(img_complet[start:end], alpha=0.7)
            axes[0, 1].legend(['R', 'G', 'B'] if cs == 'RGB' else ['C1', 'C2', 'C3'])
            axes[0, 1].grid(True, alpha=0.3)
            
            # Histogramme réduit
            axes[1, 0].set_title(f"Histogramme réduit ({bins} bins)")
            axes[1, 0].bar(range(len(img_reduit)), img_reduit, alpha=0.7)
            axes[1, 0].set_xlabel("Bins")
            axes[1, 0].grid(True, alpha=0.3)
            
            # Comparaison canaux
            axes[1, 1].set_title("Comparaison canaux")
            bins_per_channel = len(img_reduit) // 3
            for ch in range(3):
                start = ch * bins_per_channel
                end = (ch + 1) * bins_per_channel
                axes[1, 1].plot(range(bins_per_channel), img_reduit[start:end], marker='o', markersize=2)
            axes[1, 1].legend(['R', 'G', 'B'] if cs == 'RGB' else ['C1', 'C2', 'C3'])
            axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            messagebox.showerror('Erreur', f"Erreur: {str(e)}")

    def _show_comparison(self):
        if not self.results:
            messagebox.showinfo('Info', 'Effectuez d\'abord une recherche.')
            return

        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        fig.suptitle("Comparaison des résultats")

        # Image requête
        q_img = Image.open(self.query_path)
        axes[0, 0].imshow(q_img)
        axes[0, 0].set_title("Requête")
        axes[0, 0].axis('off')

        # Résultats
        for i, (name, score) in enumerate(self.results[:7]):
            row, col = divmod(i + 1, 4)
            path = os.path.join(self.dataset_path.get(), *name.split('\\'))
            if os.path.exists(path):
                img = Image.open(path)
                axes[row, col].imshow(img)
                axes[row, col].set_title(f"#{i+1}: {score:.3f}", fontsize=9)
                axes[row, col].axis('off')

        plt.tight_layout()
        plt.show()