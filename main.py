import customtkinter as ctk
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import whisper
import tempfile
import threading
import os
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier
import time
from tkinter import filedialog, messagebox
import pickle
import json

# Configuração de Backend para Windows
try:
    torchaudio.set_audio_backend("soundfile")
except Exception:
    pass  # soundfile backend optional, proceed with default

# ===== CONFIGURAÇÕES IA =====
SAMPLE_RATE = 16000
CHANNELS = 1
THRESHOLD = 0.28
VOICES_FILE = "vozes_cadastradas.pkl"
SETTINGS_FILE = "settings.json"

# ===== TRADUÇÕES =====
TRANSLATIONS = {
    "pt": {
        "title": "It's Just Notes - Transcritor com Identidade Vocal",
        "subtitle": "Transcrição Inteligente de Voz",
        "footer": "💙 by It's Just",
        "tab_transcription": "📝 Transcrição",
        "tab_voices": "🎤 Gerenciar Vozes",
        "register_speakers": "CADASTRE OS ORADORES",
        "new_voice": "Nova Voz:",
        "name_placeholder": "Nome da pessoa...",
        "record_voice": "🎤 Gravar Voz (5s)",
        "upload_audio": "📁 Subir Áudio de Voz",
        "learning_progress": "Progresso do Aprendizado:",
        "registered_voices": "VOZES CADASTRADAS",
        "no_voices": "Nenhuma voz cadastrada ainda.",
        "import_preset": "📥 Importar Preset de Vozes",
        "transcribe_audio": "TRANSCREVER ÁUDIO",
        "start_mic": "▶ Iniciar Microfone",
        "stop_process": "⏹ Parar e Processar",
        "upload_file": "📁 Subir Arquivo Longo (.mp3, .ogg, .wav)",
        "waiting": "Aguardando ação...",
        "export": "📤 Exportar",
        "delete": "🗑️ Deletar",
        "error_name": "⚠️ Digite o nome do orador!",
        "voices_missing": "Vozes Faltando",
        "voices_missing_msg": "Cadastre pelo menos uma voz na aba '🎤 Gerenciar Vozes' antes de continuar.",
        "confirm_delete": "Confirmar Exclusão",
        "confirm_delete_msg": "Tem certeza que deseja excluir a voz '{}'?",
        "success": "Sucesso ✅",
        "voice_exported": "Voz '{}' exportada com sucesso!\n\n{}",
        "voice_deleted": "Voz '{}' excluída com sucesso!",
        "voices_imported": "{} voz(es) importada(s) com sucesso!",
        "error": "Erro",
        "export_error": "Erro ao exportar voz: {}",
        "import_error": "Erro ao importar preset: {}",
        "recording": "🎙️ Gravando... Pressione 'Parar' quando terminar.\n",
        "analyzing": "⏳ Analisando áudio (Whisper)...",
        "processing": "Processando: {}%",
        "completed": "✅ Concluído 100%!",
        "transcription_start": "\n--- INÍCIO DA TRANSCRIÇÃO ---\n\n",
        "critical_error": "\n❌ Erro crítico: {}\n",
        "unknown": "Desconhecido",
        "export_voice_title": "Exportar voz: {}",
        "import_voice_title": "Importar Preset de Vozes",
        "select_audio": "Selecionar áudio de {}",
        "audio_files": "Áudio",
        "voice_preset": "It's Just Notes Voice",
        "all_files": "Todos os arquivos",
        "starting_models": "🎙️ It's Just Notes - Iniciando modelos... aguarde.",
        "voices_loaded": "✅ {} voz(es) carregada(s): {}",
        "no_voice_file": "ℹ️ Nenhum arquivo de vozes encontrado. Iniciando do zero.",
        "voices_saved": "✅ Vozes salvas em '{}'",
        "save_error": "❌ Erro ao salvar vozes: {}",
        "load_error": "❌ Erro ao carregar vozes: {}",
        "select_audio_segment": "Selecionar Trecho do Áudio",
        "select_audio_segment_title": "Escolha qual parte do áudio usar para treinar"
    },
    "en": {
        "title": "It's Just Notes - Voice Identity Transcriber",
        "subtitle": "Intelligent Voice Transcription",
        "footer": "💙 by It's Just",
        "tab_transcription": "📝 Transcription",
        "tab_voices": "🎤 Manage Voices",
        "register_speakers": "REGISTER SPEAKERS",
        "new_voice": "New Voice:",
        "name_placeholder": "Person's name...",
        "record_voice": "🎤 Record Voice (5s)",
        "upload_audio": "📁 Upload Voice Audio",
        "learning_progress": "Learning Progress:",
        "registered_voices": "REGISTERED VOICES",
        "no_voices": "No voices registered yet.",
        "import_preset": "📥 Import Voice Preset",
        "transcribe_audio": "TRANSCRIBE AUDIO",
        "start_mic": "▶ Start Microphone",
        "stop_process": "⏹ Stop and Process",
        "upload_file": "📁 Upload Long File (.mp3, .ogg, .wav)",
        "waiting": "Waiting for action...",
        "export": "📤 Export",
        "delete": "🗑️ Delete",
        "error_name": "⚠️ Enter the speaker's name!",
        "voices_missing": "Missing Voices",
        "voices_missing_msg": "Register at least one voice in the '🎤 Manage Voices' tab before continuing.",
        "confirm_delete": "Confirm Deletion",
        "confirm_delete_msg": "Are you sure you want to delete the voice '{}'?",
        "success": "Success ✅",
        "voice_exported": "Voice '{}' exported successfully!\n\n{}",
        "voice_deleted": "Voice '{}' deleted successfully!",
        "voices_imported": "{} voice(s) imported successfully!",
        "error": "Error",
        "export_error": "Error exporting voice: {}",
        "import_error": "Error importing preset: {}",
        "recording": "🎙️ Recording... Press 'Stop' when finished.\n",
        "analyzing": "⏳ Analyzing audio (Whisper)...",
        "processing": "Processing: {}%",
        "completed": "✅ Completed 100%!",
        "transcription_start": "\n--- TRANSCRIPTION START ---\n\n",
        "critical_error": "\n❌ Critical error: {}\n",
        "unknown": "Unknown",
        "export_voice_title": "Export voice: {}",
        "import_voice_title": "Import Voice Preset",
        "select_audio": "Select audio for {}",
        "audio_files": "Audio",
        "voice_preset": "It's Just Notes Voice",
        "all_files": "All files",
        "starting_models": "🎙️ It's Just Notes - Starting models... please wait.",
        "voices_loaded": "✅ {} voice(s) loaded: {}",
        "no_voice_file": "ℹ️ No voice file found. Starting from scratch.",
        "voices_saved": "✅ Voices saved to '{}'",
        "save_error": "❌ Error saving voices: {}",
        "load_error": "❌ Error loading voices: {}",
        "select_audio_segment": "Select Audio Segment",
        "select_audio_segment_title": "Choose which part of the audio to use for training"
    }
}


class ItsjustNotesApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Carrega configurações (idioma)
        self.language = self.load_settings()

        self.title(self.t("title"))
        self.geometry("900x820")

        # Estado Global
        self.recording = False
        self.audio_chunks = []
        self.known_voices = {}
        self.total_duration = 0

        print(self.t("starting_models"))
        # Carrega o modelo 'base'. Se quiser mais precisão, mude para 'small'
        self.model = whisper.load_model("base")
        self.spk_model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"}
        )

        # Carrega vozes salvas automaticamente
        self.load_voices()

        self.setup_ui()

    def t(self, key):
        """Retorna a tradução para a chave no idioma atual"""
        return TRANSLATIONS[self.language].get(key, key)

    def load_settings(self):
        """Carrega configurações salvas"""
        try:
            if os.path.exists(SETTINGS_FILE):
                with open(SETTINGS_FILE, 'r') as f:
                    settings = json.load(f)
                    return settings.get("language", "pt")
        except Exception:
            pass  # Use default language on load failure
        return "pt"

    def save_settings(self):
        """Salva configurações"""
        try:
            with open(SETTINGS_FILE, 'w') as f:
                json.dump({"language": self.language}, f)
        except Exception as e:
            print(f"Error saving settings: {e}")

    def show_help(self):
        """Mostra janela de guia de uso"""
        # Cria janela modal do mesmo tamanho e posição da janela principal
        help_window = ctk.CTkToplevel(self)
        help_window.title("❓ " + ("Guia de Uso" if self.language == "pt" else "User Guide"))
        help_window.geometry("900x820")
        help_window.grab_set()  # Modal
        help_window.resizable(False, False)

        # Posiciona na mesma posição da janela principal
        main_x = self.winfo_x()
        main_y = self.winfo_y()
        help_window.geometry(f"+{main_x}+{main_y}")

        # Header
        header = ctk.CTkFrame(help_window, fg_color="#FDB750", height=80)
        header.pack(fill="x")
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="❓ " + ("Guia de Uso" if self.language == "pt" else "User Guide"),
                     font=("Arial", 28, "bold"), text_color="#5D3A1A").pack(pady=20)

        # Conteúdo scrollable
        scroll_frame = ctk.CTkScrollableFrame(help_window, width=850, height=650)
        scroll_frame.pack(pady=10, padx=20, fill="both", expand=True)

        if self.language == "pt":
            help_text = """
🌻 BEM-VINDO AO IT'S JUST NOTES

📝 ABA TRANSCRIÇÃO
═══════════════════════════════════════════════

🎤 INICIAR MICROFONE
• Clique em "▶ Iniciar Microfone" para começar a gravar
• Fale normalmente - o app identifica quem está falando
• Clique em "⏹ Parar e Processar" quando terminar
• A transcrição aparecerá com o nome de cada pessoa

📁 SUBIR ARQUIVO LONGO
• Use para transcrever arquivos de áudio já gravados
• Formatos aceitos: MP3, OGG, WAV, M4A, FLAC
• O app processa e identifica os oradores automaticamente


🎤 ABA GERENCIAR VOZES
═══════════════════════════════════════════════

🎯 CADASTRAR NOVA VOZ
1. Digite o nome da pessoa no campo "Nova Voz"
2. Escolha uma das opções:

   🎤 GRAVAR VOZ (5s)
   • Grave 5 segundos da voz da pessoa
   • Fale de forma clara e natural
   • Evite ruídos de fundo

   📁 SUBIR ÁUDIO DE VOZ
   • Selecione um áudio com a voz da pessoa
   • Uma janela se abrirá para você escolher o trecho
   • Use entre 5 e 30 segundos de áudio limpo

🎚️ SELEÇÃO DE TRECHO DE ÁUDIO
═══════════════════════════════════════════════
Ao fazer upload de áudio para treinar uma voz:

• Arraste os círculos 🟠 (início) e 🟢 (fim) para selecionar
• Ou clique na área amarela e arraste para mover tudo junto
• ▶ Ouvir Trecho: reproduz o trecho selecionado
• ✅ Confirmar: usa o trecho para treinar a voz

⚠️ IMPORTANTE:
• Mínimo: 5 segundos de áudio
• Máximo: 30 segundos de áudio
• Use trechos onde SÓ a pessoa fala (sem música/ruído)


📋 GERENCIAR VOZES CADASTRADAS
═══════════════════════════════════════════════

📤 EXPORTAR
• Salva uma voz específica em arquivo .pkl
• Use para compartilhar ou fazer backup

📥 IMPORTAR PRESET
• Carrega vozes salvas anteriormente
• Adiciona ao seu banco de vozes atual

🗑️ DELETAR
• Remove uma voz do sistema
• Requer confirmação


💡 DICAS PARA MELHORES RESULTADOS
═══════════════════════════════════════════════

✅ Para treinar vozes:
• Use áudios com boa qualidade
• Evite música de fundo ou ruídos
• Quanto mais clara a voz, melhor o resultado

✅ Para transcrever:
• Cadastre todas as vozes ANTES de transcrever
• Fale de forma clara e pausada
• Evite sobreposição de vozes

✅ Ambiente ideal:
• Local silencioso
• Boa qualidade de microfone
• Sem eco ou reverberação


🔄 IDIOMA
═══════════════════════════════════════════════
Use os botões 🇧🇷 PT / 🇺🇸 EN no topo para mudar o idioma da interface.


💾 DADOS SALVOS
═══════════════════════════════════════════════
Suas vozes cadastradas são salvas automaticamente e estarão disponíveis na próxima vez que abrir o app.
"""
        else:  # English
            help_text = """
🌻 WELCOME TO IT'S JUST NOTES

📝 TRANSCRIPTION TAB
═══════════════════════════════════════════════

🎤 START MICROPHONE
• Click "▶ Start Microphone" to begin recording
• Speak normally - the app identifies who's speaking
• Click "⏹ Stop and Process" when done
• Transcription will show each person's name

📁 UPLOAD LONG FILE
• Use to transcribe pre-recorded audio files
• Accepted formats: MP3, OGG, WAV, M4A, FLAC
• The app processes and identifies speakers automatically


🎤 MANAGE VOICES TAB
═══════════════════════════════════════════════

🎯 REGISTER NEW VOICE
1. Type the person's name in the "New Voice" field
2. Choose one option:

   🎤 RECORD VOICE (5s)
   • Record 5 seconds of the person's voice
   • Speak clearly and naturally
   • Avoid background noise

   📁 UPLOAD VOICE AUDIO
   • Select an audio with the person's voice
   • A window will open to choose the segment
   • Use between 5 and 30 seconds of clean audio

🎚️ AUDIO SEGMENT SELECTION
═══════════════════════════════════════════════
When uploading audio to train a voice:

• Drag the 🟠 (start) and 🟢 (end) circles to select
• Or click the yellow area and drag to move both together
• ▶ Play Segment: plays the selected segment
• ✅ Confirm: uses the segment to train the voice

⚠️ IMPORTANT:
• Minimum: 5 seconds of audio
• Maximum: 30 seconds of audio
• Use segments where ONLY the person speaks (no music/noise)


📋 MANAGE REGISTERED VOICES
═══════════════════════════════════════════════

📤 EXPORT
• Saves a specific voice to a .pkl file
• Use for sharing or backup

📥 IMPORT PRESET
• Loads previously saved voices
• Adds to your current voice bank

🗑️ DELETE
• Removes a voice from the system
• Requires confirmation


💡 TIPS FOR BEST RESULTS
═══════════════════════════════════════════════

✅ To train voices:
• Use good quality audio
• Avoid background music or noise
• The clearer the voice, the better the result

✅ To transcribe:
• Register all voices BEFORE transcribing
• Speak clearly and with pauses
• Avoid voice overlap

✅ Ideal environment:
• Quiet location
• Good microphone quality
• No echo or reverberation


🔄 LANGUAGE
═══════════════════════════════════════════════
Use the 🇧🇷 PT / 🇺🇸 EN buttons at the top to change the interface language.


💾 SAVED DATA
═══════════════════════════════════════════════
Your registered voices are automatically saved and will be available next time you open the app.
"""

        # Exibe o texto
        text_widget = ctk.CTkTextbox(scroll_frame, width=820, height=600,
                                     font=("Arial", 13), wrap="word")
        text_widget.pack(pady=10, padx=10)
        text_widget.insert("1.0", help_text)
        text_widget.configure(state="disabled")  # Read-only

        # Botão fechar
        btn_close = ctk.CTkButton(help_window,
                                  text="✅ " + ("Entendi" if self.language == "pt" else "Got it"),
                                  command=help_window.destroy,
                                  width=200, height=50,
                                  fg_color="#7FB069", hover_color="#6A9B56",
                                  text_color="#FFFFFF", font=("Arial", 16, "bold"))
        btn_close.pack(pady=10)

    def toggle_language(self):
        """Alterna entre PT e EN"""
        self.language = "en" if self.language == "pt" else "pt"
        self.save_settings()
        self.refresh_ui()

    def refresh_ui(self):
        """Atualiza todos os textos da interface"""
        self.title(self.t("title"))

        # Header
        self.lbl_subtitle.configure(text=self.t("subtitle"))
        self.btn_language.configure(text="🇧🇷 PT" if self.language == "en" else "🇺🇸 EN")

        # Footer
        self.lbl_footer.configure(text=self.t("footer"))

        # Atualiza os nomes das tabs diretamente no segmented button
        try:
            current_tab = self.tabview.get()  # Salva a tab atual

            # Pega os nomes atuais das tabs
            old_tab_names = self.tabview._name_list.copy()

            # Cria os novos nomes
            new_names = [self.t("tab_voices"), self.t("tab_transcription")]

            # Atualiza o segmented button com os novos nomes
            self.tabview._segmented_button.configure(values=new_names)
            self.tabview._name_list = new_names

            # Atualiza o dicionário de tabs
            new_tab_dict = {}
            for i, old_name in enumerate(old_tab_names):
                new_tab_dict[new_names[i]] = self.tabview._tab_dict[old_name]
            self.tabview._tab_dict = new_tab_dict

            # Restaura a tab que estava selecionada
            if current_tab == old_tab_names[0]:
                self.tabview.set(new_names[0])
            elif current_tab == old_tab_names[1]:
                self.tabview.set(new_names[1])
        except Exception as e:
            print(f"Erro ao atualizar tabs: {e}")

        # Atualiza textos da aba de vozes
        self.lbl_register_speakers.configure(text=self.t("register_speakers"))
        self.lbl_new_voice.configure(text=self.t("new_voice"))
        self.entry_name.configure(placeholder_text=self.t("name_placeholder"))
        self.btn_learn_mic.configure(text=self.t("record_voice"))
        self.btn_learn_file.configure(text=self.t("upload_audio"))
        self.lbl_learning_progress.configure(text=self.t("learning_progress"))
        self.lbl_registered_voices.configure(text=self.t("registered_voices"))
        self.btn_import.configure(text=self.t("import_preset"))

        # Atualiza textos da aba de transcrição
        self.lbl_transcribe_audio.configure(text=self.t("transcribe_audio"))
        self.btn_start.configure(text=self.t("start_mic"))
        self.btn_stop.configure(text=self.t("stop_process"))
        self.btn_upload.configure(text=self.t("upload_file"))
        self.lbl_progress.configure(text=self.t("waiting"))

        # Atualiza lista de vozes
        self.update_voices_list()

    def setup_ui(self):
        # Header com branding e botão de idioma - TEMA GIRASSOL VIBRANTE E ACONCHEGANTE
        header_frame = ctk.CTkFrame(self, fg_color="#FDB750", height=100)  # Amarelo dourado vibrante
        header_frame.pack(fill="x", padx=0, pady=0)
        header_frame.pack_propagate(False)

        # Título e botão de idioma na mesma linha
        title_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_frame.pack(expand=True)

        ctk.CTkLabel(title_frame, text="🌻 It's Just Notes",
                     font=("Arial", 32, "bold"), text_color="#5D3A1A").pack(pady=(8, 0))  # Marrom chocolate quente

        self.lbl_subtitle = ctk.CTkLabel(title_frame, text=self.t("subtitle"),
                                         font=("Arial", 14, "italic"), text_color="#8B5A3C")  # Caramelo escuro
        self.lbl_subtitle.pack()

        # Botão de ajuda no canto superior esquerdo
        self.btn_help = ctk.CTkButton(header_frame,
                                      text="❓",
                                      command=self.show_help,
                                      width=50, height=40,
                                      fg_color="#C48845", hover_color="#B5753A",  # Bronze quente (mesma cor do idioma)
                                      font=("Arial", 18, "bold"))
        self.btn_help.place(relx=0.05, rely=0.5, anchor="w")

        # Botão de idioma no canto superior direito
        self.btn_language = ctk.CTkButton(header_frame,
                                          text="🇺🇸 EN" if self.language == "pt" else "🇧🇷 PT",
                                          command=self.toggle_language,
                                          width=110, height=40,
                                          fg_color="#C48845", hover_color="#B5753A",  # Bronze quente
                                          font=("Arial", 14, "bold"))
        self.btn_language.place(relx=0.95, rely=0.5, anchor="e")

        # TabView com cores customizadas - contraste alto para legibilidade perfeita
        self.tabview = ctk.CTkTabview(self,
                                      segmented_button_fg_color="#C48845",  # Bronze quente fundo geral
                                      segmented_button_selected_color="#A0713F",  # Bronze escuro selecionado
                                      segmented_button_selected_hover_color="#8B5E2F",  # Marrom bronze hover
                                      segmented_button_unselected_color="#C48845",  # Bronze quente não selecionado
                                      segmented_button_unselected_hover_color="#B07840",  # Bronze médio hover
                                      text_color="#FFFFFF",  # BRANCO para tab selecionada
                                      text_color_disabled="#2D1810")  # Marrom muito escuro para não selecionada
        self.tabview.pack(padx=20, pady=15, fill="both", expand=True)

        self.tab_voices = self.tabview.add(self.t("tab_voices"))
        self.tab_record = self.tabview.add(self.t("tab_transcription"))

        self.setup_voices_tab()
        self.setup_transcription_tab()

        # Footer com créditos
        footer_frame = ctk.CTkFrame(self, fg_color="transparent", height=30)
        footer_frame.pack(fill="x", side="bottom", pady=5)
        self.lbl_footer = ctk.CTkLabel(footer_frame, text=self.t("footer"),
                                       font=("Arial", 11, "italic"), text_color="#FDB750")  # Dourado vibrante
        self.lbl_footer.pack()

    def setup_voices_tab(self):
        """Configura a aba de gerenciamento de vozes"""
        # Limpa a aba
        for widget in self.tab_voices.winfo_children():
            widget.destroy()

        self.lbl_register_speakers = ctk.CTkLabel(self.tab_voices, text=self.t("register_speakers"),
                                                  font=("Arial", 22, "bold"))
        self.lbl_register_speakers.pack(pady=8)

        # Frame para cadastrar nova voz
        frame_add = ctk.CTkFrame(self.tab_voices, fg_color="#2b2b2b", corner_radius=10)
        frame_add.pack(pady=8, padx=20, fill="x")

        self.lbl_new_voice = ctk.CTkLabel(frame_add, text=self.t("new_voice"),
                                          font=("Arial", 15, "bold"))
        self.lbl_new_voice.pack(pady=(8, 3))

        self.entry_name = ctk.CTkEntry(frame_add, placeholder_text=self.t("name_placeholder"),
                                       width=400, height=45, font=("Arial", 14))
        self.entry_name.pack(pady=3)

        self.lbl_error_voices = ctk.CTkLabel(frame_add, text="", text_color="#FF5555",
                                             font=("Arial", 13, "bold"))
        self.lbl_error_voices.pack()

        frame_learn = ctk.CTkFrame(frame_add, fg_color="transparent")
        frame_learn.pack(pady=8, padx=10)

        # Botões com cores vibrantes e aconchegantes (3 botões na mesma linha)
        self.btn_learn_mic = ctk.CTkButton(frame_learn, text=self.t("record_voice"),
                                           command=self.start_learning_mic,
                                           height=45, width=190,
                                           fg_color="#E87444", hover_color="#D9622F",  # Terracota vibrante
                                           text_color="#FFFFFF", font=("Arial", 13, "bold"))
        self.btn_learn_mic.grid(row=0, column=0, padx=5, pady=8)

        self.btn_learn_file = ctk.CTkButton(frame_learn, text=self.t("upload_audio"),
                                            command=self.start_learning_file,
                                            height=45, width=190,
                                            fg_color="#FFBD59", hover_color="#FDAA2F",  # Âmbar dourado
                                            text_color="#5D3A1A", font=("Arial", 13, "bold"))
        self.btn_learn_file.grid(row=0, column=1, padx=5, pady=8)

        self.btn_import = ctk.CTkButton(frame_learn, text=self.t("import_preset"),
                                        command=self.import_preset, height=45, width=190,
                                        fg_color="#7FB069", hover_color="#6A9B56",  # Verde folha vivo
                                        text_color="#FFFFFF", font=("Arial", 13, "bold"))
        self.btn_import.grid(row=0, column=2, padx=5, pady=8)

        self.lbl_learning_progress = ctk.CTkLabel(frame_add, text=self.t("learning_progress"),
                                                  font=("Arial", 13))
        self.lbl_learning_progress.pack(pady=(3, 0))
        self.prog_learn = ctk.CTkProgressBar(frame_add, width=550, progress_color="#FFBD59")  # Âmbar dourado
        self.prog_learn.set(0)
        self.prog_learn.pack(pady=8, padx=10)

        # Separador
        ctk.CTkLabel(self.tab_voices, text="—" * 50, text_color="#444444").pack(pady=5)

        # Lista de vozes cadastradas
        self.lbl_registered_voices = ctk.CTkLabel(self.tab_voices, text=self.t("registered_voices"),
                                                  font=("Arial", 18, "bold"))
        self.lbl_registered_voices.pack(pady=3)

        # Frame scrollable para lista de vozes (altura reduzida para caber tudo)
        self.voices_list_frame = ctk.CTkScrollableFrame(self.tab_voices, width=820, height=170)
        self.voices_list_frame.pack(pady=5, padx=20, fill="x")

        # Atualiza a lista de vozes
        self.update_voices_list()

    def setup_transcription_tab(self):
        """Configura a aba de transcrição"""
        # Limpa a aba
        for widget in self.tab_record.winfo_children():
            widget.destroy()

        self.lbl_transcribe_audio = ctk.CTkLabel(self.tab_record, text=self.t("transcribe_audio"),
                                                 font=("Arial", 22, "bold"))
        self.lbl_transcribe_audio.pack(pady=8)

        frame_btns = ctk.CTkFrame(self.tab_record, fg_color="transparent")
        frame_btns.pack(pady=8)

        self.btn_start = ctk.CTkButton(frame_btns, text=self.t("start_mic"),
                                       fg_color="#27AE60", hover_color="#229954",
                                       command=self.start_main_record, width=200, height=50,
                                       text_color="#FFFFFF", font=("Arial", 15, "bold"))
        self.btn_start.grid(row=0, column=0, padx=5)

        self.btn_stop = ctk.CTkButton(frame_btns, text=self.t("stop_process"),
                                      fg_color="#E74C3C", hover_color="#CB4335",
                                      command=self.stop_main_record, state="disabled",
                                      width=200, height=50,
                                      text_color="#FFFFFF", font=("Arial", 15, "bold"))
        self.btn_stop.grid(row=0, column=1, padx=5)

        self.btn_upload = ctk.CTkButton(self.tab_record, text=self.t("upload_file"),
                                        width=420, height=50,
                                        command=self.upload_for_transcription,
                                        fg_color="#FFBD59", hover_color="#FDAA2F",
                                        text_color="#5D3A1A", font=("Arial", 15, "bold"))
        self.btn_upload.pack(pady=8)

        self.lbl_progress = ctk.CTkLabel(self.tab_record, text=self.t("waiting"),
                                         font=("Arial", 14))
        self.lbl_progress.pack(pady=(8, 0))

        self.prog_transcribe = ctk.CTkProgressBar(self.tab_record, width=700,
                                                  progress_color="#FFBD59")  # Amarelo dourado
        self.prog_transcribe.set(0)
        self.prog_transcribe.pack(pady=8)

        self.txt_output = ctk.CTkTextbox(self.tab_record, width=800, height=350,
                                         font=("Consolas", 13))
        self.txt_output.pack(pady=8, padx=10)

    # ===== GERENCIAMENTO DA LISTA DE VOZES =====

    def update_voices_list(self):
        """Atualiza a exibição da lista de vozes cadastradas"""
        # Limpa a lista atual
        for widget in self.voices_list_frame.winfo_children():
            widget.destroy()

        if not self.known_voices:
            ctk.CTkLabel(self.voices_list_frame, text=self.t("no_voices"),
                         font=("Arial", 15, "italic"), text_color="#888888").pack(pady=20)
            return

        # Cria um item para cada voz
        for name in self.known_voices.keys():
            self.create_voice_item(name)

    def create_voice_item(self, name):
        """Cria um item visual para uma voz na lista"""
        # Frame para cada voz
        voice_frame = ctk.CTkFrame(self.voices_list_frame, fg_color="#3a3a3a", corner_radius=8)
        voice_frame.pack(pady=5, padx=10, fill="x")

        # Nome da voz (à esquerda)
        ctk.CTkLabel(voice_frame, text=f"🎤 {name}", font=("Arial", 16, "bold"),
                     anchor="w").pack(side="left", padx=20, pady=15)

        # Frame para botões (à direita)
        btn_frame = ctk.CTkFrame(voice_frame, fg_color="transparent")
        btn_frame.pack(side="right", padx=10, pady=10)

        # Botão Exportar - Amarelo dourado
        btn_export = ctk.CTkButton(btn_frame, text=self.t("export"), width=130, height=38,
                                   fg_color="#F5C85C", hover_color="#E3B850",
                                   text_color="#6B4423", font=("Arial", 14, "bold"),
                                   command=lambda: self.export_voice(name))
        btn_export.pack(side="left", padx=5)

        # Botão Deletar - Vermelho
        btn_delete = ctk.CTkButton(btn_frame, text=self.t("delete"), width=130, height=38,
                                   fg_color="#C0392B", hover_color="#A93226",
                                   text_color="#FFFFFF", font=("Arial", 14, "bold"),
                                   command=lambda: self.delete_voice(name))
        btn_delete.pack(side="left", padx=5)

    # ===== FUNÇÕES: SALVAR/CARREGAR/EXPORTAR/IMPORTAR =====

    def save_voices(self):
        """Salva as vozes cadastradas em arquivo"""
        try:
            voices_to_save = {}
            for name, embedding in self.known_voices.items():
                if isinstance(embedding, torch.Tensor):
                    voices_to_save[name] = embedding.cpu().numpy()
                else:
                    voices_to_save[name] = embedding

            with open(VOICES_FILE, 'wb') as f:
                pickle.dump(voices_to_save, f)
            print(self.t("voices_saved").format(VOICES_FILE))
        except Exception as e:
            print(self.t("save_error").format(e))

    def load_voices(self):
        """Carrega as vozes do arquivo ao iniciar"""
        try:
            if os.path.exists(VOICES_FILE):
                with open(VOICES_FILE, 'rb') as f:
                    loaded_voices = pickle.load(f)

                self.known_voices = {}
                for name, embedding in loaded_voices.items():
                    if isinstance(embedding, np.ndarray):
                        self.known_voices[name] = torch.from_numpy(embedding)
                    else:
                        self.known_voices[name] = embedding

                print(self.t("voices_loaded").format(len(self.known_voices),
                                                     ', '.join(self.known_voices.keys())))
            else:
                print(self.t("no_voice_file"))
        except Exception as e:
            print(self.t("load_error").format(e))
            self.known_voices = {}

    def export_voice(self, name):
        """Exporta uma voz específica para arquivo"""
        try:
            filepath = filedialog.asksaveasfilename(
                title=self.t("export_voice_title").format(name),
                defaultextension=".pkl",
                initialfile=f"voice_{name.replace(' ', '_')}.pkl",
                filetypes=[(self.t("voice_preset"), "*.pkl"),
                           (self.t("all_files"), "*.*")]
            )

            if filepath:
                embedding = self.known_voices[name]
                if isinstance(embedding, torch.Tensor):
                    embedding = embedding.cpu().numpy()

                voice_data = {name: embedding}

                with open(filepath, 'wb') as f:
                    pickle.dump(voice_data, f)

                messagebox.showinfo(self.t("success"),
                                    self.t("voice_exported").format(name, filepath))
        except Exception as e:
            messagebox.showerror(self.t("error"),
                                 self.t("export_error").format(str(e)))

    def import_preset(self):
        """Importa vozes de um arquivo preset"""
        try:
            filepath = filedialog.askopenfilename(
                title=self.t("import_voice_title"),
                filetypes=[(self.t("voice_preset"), "*.pkl"),
                           (self.t("all_files"), "*.*")]
            )

            if filepath:
                with open(filepath, 'rb') as f:
                    loaded_voices = pickle.load(f)

                imported_count = 0
                for name, embedding in loaded_voices.items():
                    if isinstance(embedding, np.ndarray):
                        self.known_voices[name] = torch.from_numpy(embedding)
                    else:
                        self.known_voices[name] = embedding
                    imported_count += 1

                self.save_voices()
                self.update_voices_list()

                messagebox.showinfo(self.t("success"),
                                    self.t("voices_imported").format(imported_count))
        except Exception as e:
            messagebox.showerror(self.t("error"),
                                 self.t("import_error").format(str(e)))

    def delete_voice(self, name):
        """Exclui uma voz específica"""
        result = messagebox.askyesno(self.t("confirm_delete"),
                                     self.t("confirm_delete_msg").format(name))
        if result:
            del self.known_voices[name]
            self.save_voices()
            self.update_voices_list()
            messagebox.showinfo(self.t("success"),
                                self.t("voice_deleted").format(name))

    # ===== FUNÇÕES DE APOIO E UX =====

    def show_voice_error(self, text):
        self.lbl_error_voices.configure(text=text)
        self.after(4000, lambda: self.lbl_error_voices.configure(text=""))

    def check_voices_exist(self):
        if not self.known_voices:
            messagebox.showwarning(self.t("voices_missing"),
                                   self.t("voices_missing_msg"))
            self.tabview.set(self.t("tab_voices"))
            self.entry_name.focus()
            return False
        return True

    # ===== APRENDIZADO DE VOZ =====

    def start_learning_mic(self):
        name = self.entry_name.get().strip()
        if not name:
            self.show_voice_error(self.t("error_name"))
            return
        self.btn_learn_mic.configure(state="disabled")
        self.btn_learn_file.configure(state="disabled")
        threading.Thread(target=self.learning_mic_process, args=(name,), daemon=True).start()

    def learning_mic_process(self, name):
        try:
            duration = 5
            audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS)
            for i in range(101):
                self.prog_learn.set(i / 100)
                time.sleep(duration / 100)
            sd.wait()
            fd, path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            write(path, SAMPLE_RATE, audio)
            self.generate_embedding(name, path)
            os.remove(path)
        finally:
            self.after(0, lambda: self.btn_learn_mic.configure(state="normal"))
            self.after(0, lambda: self.btn_learn_file.configure(state="normal"))

    def start_learning_file(self):
        name = self.entry_name.get().strip()
        if not name:
            self.show_voice_error(self.t("error_name"))
            return

        p = filedialog.askopenfilename(title=self.t("select_audio").format(name),
                                       filetypes=[(self.t("audio_files"),
                                                   "*.wav *.mp3 *.m4a *.flac *.ogg")])
        if p:
            # Abre janela de seleção de trecho
            self.open_audio_selection_window(name, p)

    def open_audio_selection_window(self, name, file_path):
        """Abre janela para selecionar trecho do áudio"""
        # Carrega informações do áudio
        try:
            info = torchaudio.info(file_path)
            total_duration = info.num_frames / info.sample_rate

            # Cria janela modal do mesmo tamanho da janela principal
            selection_window = ctk.CTkToplevel(self)
            selection_window.title(
                self.t("select_audio_segment") if hasattr(self, 'language') else "Select Audio Segment")
            selection_window.geometry("900x820")
            selection_window.grab_set()  # Modal
            selection_window.resizable(False, False)

            # Posiciona na mesma posição da janela principal
            main_x = self.winfo_x()
            main_y = self.winfo_y()
            selection_window.geometry(f"+{main_x}+{main_y}")

            # Conteúdo
            ctk.CTkLabel(selection_window,
                         text=f"🎵 {self.t('select_audio_segment_title') if self.language == 'pt' else 'Select Audio Segment'}",
                         font=("Arial", 24, "bold")).pack(pady=20)

            # Info do áudio
            info_frame = ctk.CTkFrame(selection_window, fg_color="#2b2b2b", corner_radius=10)
            info_frame.pack(pady=15, padx=40, fill="x")

            ctk.CTkLabel(info_frame,
                         text=f"📁 {os.path.basename(file_path)}",
                         font=("Arial", 15, "bold")).pack(pady=8)

            duration_text = "Duração total" if self.language == "pt" else "Total duration"
            ctk.CTkLabel(info_frame,
                         text=f"⏱️ {duration_text}: {total_duration:.1f}s",
                         font=("Arial", 16)).pack(pady=5)

            max_text = "Mínimo: 5s | Máximo: 30s" if self.language == "pt" else "Minimum: 5s | Maximum: 30s"
            ctk.CTkLabel(info_frame,
                         text=f"⚠️ {max_text}",
                         font=("Arial", 16), text_color="#F39C12").pack(pady=8)

            # Frame do range slider customizado
            slider_frame = ctk.CTkFrame(selection_window, fg_color="transparent")
            slider_frame.pack(pady=25, padx=50, fill="x")

            # Labels de tempo
            time_frame = ctk.CTkFrame(slider_frame, fg_color="transparent")
            time_frame.pack(fill="x", pady=5)

            start_label = ctk.CTkLabel(time_frame, text="⏮️ 0.0s",
                                       font=("Arial", 14, "bold"), text_color="#D9834A")  # Terracota
            start_label.pack(side="left")

            end_label = ctk.CTkLabel(time_frame, text=f"⏭️ {min(5, total_duration):.1f}s",
                                     font=("Arial", 14, "bold"), text_color="#8FAF6F")  # Verde oliva
            end_label.pack(side="right")

            # Canvas para o range slider
            canvas_height = 100
            canvas = ctk.CTkCanvas(slider_frame, height=canvas_height, bg="#1a1a1a",
                                   highlightthickness=0)
            canvas.pack(fill="x", pady=10)

            # Variáveis do slider
            slider_data = {
                'start': 0,
                'end': min(5, total_duration),  # Começa selecionando os primeiros 5s
                'total': total_duration,
                'dragging': None,
                'canvas_width': 800  # Aumentado de 700 para 800
            }

            def draw_slider():
                """Desenha o range slider"""
                canvas.delete("all")
                width = slider_data['canvas_width']
                height = canvas_height

                # Barra de fundo (cinza escuro)
                bar_y = height // 2
                bar_height = 10  # Aumentado de 8 para 10
                canvas.create_rectangle(10, bar_y - bar_height // 2, width - 10, bar_y + bar_height // 2,
                                        fill="#3a3a3a", outline="")

                # Calcula posições
                start_x = 10 + (slider_data['start'] / slider_data['total']) * (width - 20)
                end_x = 10 + (slider_data['end'] / slider_data['total']) * (width - 20)

                # Área selecionada (amarelo dourado rico)
                canvas.create_rectangle(start_x, bar_y - bar_height // 2, end_x, bar_y + bar_height // 2,
                                        fill="#F5C85C", outline="")  # Amarelo dourado vivo

                # Ícone de "mover" no meio da área dourada (se tiver espaço suficiente)
                if (end_x - start_x) > 40:
                    middle_x = (start_x + end_x) / 2
                    # Desenha setas esquerda-direita
                    arrow_size = 8
                    # Seta esquerda
                    canvas.create_line(middle_x - 12, bar_y, middle_x - 4, bar_y,
                                       fill="#6B4423", width=2, arrow="first", arrowshape=(6, 8, 3))  # Chocolate
                    # Seta direita
                    canvas.create_line(middle_x + 4, bar_y, middle_x + 12, bar_y,
                                       fill="#6B4423", width=2, arrow="last", arrowshape=(6, 8, 3))  # Chocolate

                # Handle de início (terracota rico)
                handle_size = 24
                canvas.create_oval(start_x - handle_size // 2, bar_y - handle_size // 2,
                                   start_x + handle_size // 2, bar_y + handle_size // 2,
                                   fill="#D9834A", outline="#C7733E", width=3, tags="start_handle")

                # Handle de fim (verde oliva)
                canvas.create_oval(end_x - handle_size // 2, bar_y - handle_size // 2,
                                   end_x + handle_size // 2, bar_y + handle_size // 2,
                                   fill="#8FAF6F", outline="#7D9B5F", width=3, tags="end_handle")

                # Linhas verticais e labels de tempo
                canvas.create_line(start_x, bar_y + bar_height // 2 + 5, start_x, bar_y + bar_height // 2 + 15,
                                   fill="#D9834A", width=2)
                canvas.create_text(start_x, bar_y + bar_height // 2 + 25,
                                   text=f"{slider_data['start']:.1f}s",
                                   fill="#D9834A", font=("Arial", 11, "bold"))

                canvas.create_line(end_x, bar_y + bar_height // 2 + 5, end_x, bar_y + bar_height // 2 + 15,
                                   fill="#8FAF6F", width=2)
                canvas.create_text(end_x, bar_y + bar_height // 2 + 25,
                                   text=f"{slider_data['end']:.1f}s",
                                   fill="#8FAF6F", font=("Arial", 11, "bold"))

                # Atualiza labels
                start_label.configure(text=f"⏮️ {slider_data['start']:.1f}s", text_color="#D9834A")  # Terracota
                end_label.configure(text=f"⏭️ {slider_data['end']:.1f}s", text_color="#8FAF6F")  # Verde oliva

            def on_press(event):
                """Detecta qual handle foi clicado ou se clicou na área selecionada"""
                x = event.x
                width = slider_data['canvas_width']

                start_x = 10 + (slider_data['start'] / slider_data['total']) * (width - 20)
                end_x = 10 + (slider_data['end'] / slider_data['total']) * (width - 20)

                # Verifica qual handle está mais próximo
                dist_start = abs(x - start_x)
                dist_end = abs(x - end_x)

                # Se clicar perto de um handle (20px de tolerância)
                if dist_start < 20:
                    slider_data['dragging'] = 'start'
                elif dist_end < 20:
                    slider_data['dragging'] = 'end'
                # Se clicar na área verde entre os handles (arrasta os dois juntos)
                elif start_x < x < end_x:
                    slider_data['dragging'] = 'both'
                    slider_data['drag_offset'] = x  # Guarda onde clicou para calcular o movimento

            def on_drag(event):
                """Arrasta o handle"""
                if slider_data['dragging']:
                    width = slider_data['canvas_width']
                    x = max(10, min(event.x, width - 10))

                    if slider_data['dragging'] == 'both':
                        # Arrasta os dois juntos mantendo o intervalo
                        delta_x = x - slider_data['drag_offset']
                        slider_data['drag_offset'] = x

                        # Calcula o delta em tempo
                        delta_time = (delta_x / (width - 20)) * slider_data['total']

                        new_start = slider_data['start'] + delta_time
                        new_end = slider_data['end'] + delta_time

                        # Valida limites
                        if new_start < 0:
                            new_end = new_end - new_start  # Ajusta o fim
                            new_start = 0
                        elif new_end > slider_data['total']:
                            new_start = new_start - (new_end - slider_data['total'])
                            new_end = slider_data['total']

                        slider_data['start'] = max(0, new_start)
                        slider_data['end'] = min(slider_data['total'], new_end)
                    else:
                        # Calcula o tempo baseado na posição
                        time_value = ((x - 10) / (width - 20)) * slider_data['total']

                        if slider_data['dragging'] == 'start':
                            # Não pode passar do fim menos 5s
                            slider_data['start'] = max(0, min(time_value, slider_data['end'] - 5))
                        elif slider_data['dragging'] == 'end':
                            # Não pode ser menor que o início mais 5s
                            slider_data['end'] = max(slider_data['start'] + 5, min(time_value, slider_data['total']))

                        # Valida limite de 30s
                        duration = slider_data['end'] - slider_data['start']
                        if duration > 30:
                            if slider_data['dragging'] == 'end':
                                slider_data['end'] = slider_data['start'] + 30
                            else:
                                slider_data['start'] = slider_data['end'] - 30

                    draw_slider()
                    update_preview()

            def on_release(event):
                """Solta o handle"""
                slider_data['dragging'] = None

            def on_motion(event):
                """Muda o cursor quando passa sobre áreas arrastáveis"""
                x = event.x
                width = slider_data['canvas_width']

                start_x = 10 + (slider_data['start'] / slider_data['total']) * (width - 20)
                end_x = 10 + (slider_data['end'] / slider_data['total']) * (width - 20)

                dist_start = abs(x - start_x)
                dist_end = abs(x - end_x)

                # Cursor de mão para handles ou área selecionada
                if dist_start < 20 or dist_end < 20 or (start_x < x < end_x):
                    canvas.config(cursor="hand2")
                else:
                    canvas.config(cursor="arrow")

            def on_configure(event):
                """Atualiza o tamanho do canvas"""
                slider_data['canvas_width'] = event.width
                draw_slider()

            # Bind dos eventos
            canvas.bind("<Button-1>", on_press)
            canvas.bind("<B1-Motion>", on_drag)
            canvas.bind("<ButtonRelease-1>", on_release)
            canvas.bind("<Motion>", on_motion)
            canvas.bind("<Configure>", on_configure)

            # Preview e erro
            preview_frame = ctk.CTkFrame(slider_frame, fg_color="#2b2b2b", corner_radius=8)
            preview_frame.pack(fill="x", pady=15)

            preview_text = "Será usado" if self.language == "pt" else "Will use"
            preview_label = ctk.CTkLabel(preview_frame,
                                         text=f"✅ {preview_text}: 0.0s → {min(5, total_duration):.1f}s",
                                         font=("Arial", 14, "bold"), text_color="#8FAF6F")  # Verde oliva
            preview_label.pack(pady=4)

            duration_label = ctk.CTkLabel(preview_frame,
                                          text=f"⏱️ {min(5, total_duration):.1f}s",
                                          font=("Arial", 16, "bold"), text_color="#F5C85C")  # Amarelo dourado
            duration_label.pack(pady=2)

            error_label = ctk.CTkLabel(slider_frame, text="",
                                       font=("Arial", 13, "bold"), text_color="#E74C3C")
            error_label.pack(pady=2)

            def update_preview():
                """Atualiza o preview"""
                start = slider_data['start']
                end = slider_data['end']
                duration = end - start

                error_label.configure(text="")

                if duration < 5:
                    error_label.configure(
                        text="⚠️ Duração mínima: 5s" if self.language == "pt" else "⚠️ Minimum duration: 5s")
                elif duration > 30:
                    error_label.configure(
                        text="⚠️ Duração máxima: 30s" if self.language == "pt" else "⚠️ Maximum duration: 30s")

                preview_label.configure(text=f"✅ {preview_text}: {start:.1f}s → {end:.1f}s")
                duration_label.configure(text=f"⏱️ {duration:.1f}s")

            # Desenha o slider inicial
            draw_slider()

            # Botões de ação (todos na mesma linha)
            action_frame = ctk.CTkFrame(selection_window, fg_color="transparent")
            action_frame.pack(pady=20)

            play_button_text = "▶ Ouvir Trecho" if self.language == "pt" else "▶ Play Segment"
            btn_play = ctk.CTkButton(action_frame, text=play_button_text,
                                     width=200, height=50,
                                     fg_color="#D9834A", hover_color="#C7733E",  # Terracota rico
                                     text_color="#FFFFFF", font=("Arial", 14, "bold"),
                                     command=lambda: self.play_audio_segment_range(file_path, slider_data, btn_play))
            btn_play.grid(row=0, column=0, padx=8)

            def confirm_selection():
                start = slider_data['start']
                end = slider_data['end']
                duration = end - start

                if duration < 5 or duration > 30:
                    return

                sd.stop()
                selection_window.destroy()
                self.prog_learn.set(0.5)
                self.btn_learn_mic.configure(state="disabled")
                self.btn_learn_file.configure(state="disabled")
                threading.Thread(target=self.learning_file_process_with_segment,
                                 args=(name, file_path, start, duration), daemon=True).start()

            confirm_text = "✅ Confirmar e Treinar" if self.language == "pt" else "✅ Confirm & Train"
            btn_confirm = ctk.CTkButton(action_frame, text=confirm_text,
                                        command=confirm_selection,
                                        width=240, height=50,
                                        fg_color="#8FAF6F", hover_color="#7D9B5F",  # Verde oliva vivo
                                        text_color="#FFFFFF", font=("Arial", 14, "bold"))
            btn_confirm.grid(row=0, column=1, padx=8)

            cancel_text = "❌ Cancelar" if self.language == "pt" else "❌ Cancel"
            btn_cancel = ctk.CTkButton(action_frame, text=cancel_text,
                                       command=lambda: [sd.stop(), selection_window.destroy()],
                                       width=180, height=50,
                                       fg_color="#E74C3C", hover_color="#C0392B",
                                       text_color="#FFFFFF", font=("Arial", 14, "bold"))
            btn_cancel.grid(row=0, column=2, padx=8)

        except Exception as e:
            messagebox.showerror(self.t("error"), f"Erro ao carregar áudio: {str(e)}")

    def play_audio_segment_range(self, file_path, slider_data, button):
        """Reproduz o trecho selecionado usando o range slider"""
        try:
            start = slider_data['start']
            end = slider_data['end']
            duration = end - start

            if duration <= 0 or duration > 30:
                return

            sd.stop()

            original_text = button.cget("text")
            original_color = button.cget("fg_color")
            stop_text = "⏹ Parar Áudio" if self.language == "pt" else "⏹ Stop Audio"
            button.configure(text=stop_text, fg_color="#E74C3C")

            start_frame = int(start * SAMPLE_RATE)
            num_frames = int(duration * SAMPLE_RATE)

            signal, fs = torchaudio.load(file_path, frame_offset=start_frame, num_frames=num_frames)

            if signal.shape[0] > 1:
                signal = torch.mean(signal, dim=0, keepdim=True)

            if fs != SAMPLE_RATE:
                signal = torchaudio.transforms.Resample(fs, SAMPLE_RATE)(signal)

            audio_data = signal.squeeze().numpy()

            def play_thread():
                try:
                    sd.play(audio_data, SAMPLE_RATE)
                    sd.wait()
                except Exception:
                    pass
                finally:
                    self.after(0, lambda: button.configure(text=original_text, fg_color=original_color))

            threading.Thread(target=play_thread, daemon=True).start()

        except Exception as e:
            messagebox.showerror(self.t("error"), f"Erro ao reproduzir áudio: {str(e)}")
            button.configure(text=original_text, fg_color=original_color)

    def learning_file_process_with_segment(self, name, file_path, start_time, duration):
        """Processa arquivo de áudio com segmento específico"""
        try:
            # Calcula frames
            start_frame = int(start_time * SAMPLE_RATE)
            num_frames = int(duration * SAMPLE_RATE)

            # Carrega apenas o segmento selecionado
            signal, fs = torchaudio.load(file_path, frame_offset=start_frame, num_frames=num_frames)

            if signal.shape[0] > 1:
                signal = torch.mean(signal, dim=0, keepdim=True)
            if fs != SAMPLE_RATE:
                signal = torchaudio.transforms.Resample(fs, SAMPLE_RATE)(signal)

            fd, temp_p = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            torchaudio.save(temp_p, signal, SAMPLE_RATE)
            self.generate_embedding(name, temp_p)
            os.remove(temp_p)
            self.after(0, lambda: self.prog_learn.set(1.0))
        except Exception as e:
            msg = str(e)
            self.after(0, lambda: self.show_voice_error(f"{self.t('error')}: {msg}"))
        finally:
            self.after(0, lambda: self.btn_learn_mic.configure(state="normal"))
            self.after(0, lambda: self.btn_learn_file.configure(state="normal"))

    def generate_embedding(self, name, path):
        signal, _ = torchaudio.load(path)
        with torch.no_grad():
            emb = self.spk_model.encode_batch(signal).squeeze(0)
        self.known_voices[name] = emb

        # Salva automaticamente após adicionar nova voz
        self.save_voices()

        # Atualiza a lista visual
        self.after(0, lambda: self.update_voices_list())
        self.after(0, lambda: self.entry_name.delete(0, 'end'))

    # ===== TRANSCRIÇÃO =====

    def upload_for_transcription(self):
        if not self.check_voices_exist(): return
        p = filedialog.askopenfilename(filetypes=[(self.t("audio_files"),
                                                   "*.wav *.mp3 *.m4a *.flac *.ogg")])
        if p:
            self.txt_output.delete("1.0", "end")
            threading.Thread(target=self.process_audio, args=(p, False), daemon=True).start()

    def start_main_record(self):
        if not self.check_voices_exist(): return
        self.recording = True
        self.btn_stop.configure(state="normal")
        self.btn_start.configure(state="disabled")
        self.audio_chunks = []
        self.txt_output.delete("1.0", "end")
        self.txt_output.insert("end", self.t("recording"))
        threading.Thread(target=self.stream_audio, daemon=True).start()

    def stream_audio(self):
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                            callback=lambda i, f, t, s: self.audio_chunks.append(i.copy())):
            while self.recording: time.sleep(0.1)

    def stop_main_record(self):
        self.recording = False
        self.btn_stop.configure(state="disabled")
        self.btn_start.configure(state="normal")
        sd.stop()
        if not self.audio_chunks: return
        full_audio = np.concatenate(self.audio_chunks, axis=0)
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        write(path, SAMPLE_RATE, full_audio)
        threading.Thread(target=self.process_audio, args=(path, True), daemon=True).start()

    def process_audio(self, path, is_temp=False):
        try:
            info = torchaudio.info(path)
            self.total_duration = info.num_frames / info.sample_rate

            self.after(0, lambda: self.lbl_progress.configure(text=self.t("analyzing")))

            result = self.model.transcribe(path, language=None, fp16=False)

            signal, fs = torchaudio.load(path)
            if signal.shape[0] > 1: signal = torch.mean(signal, dim=0, keepdim=True)
            if fs != SAMPLE_RATE: signal = torchaudio.transforms.Resample(fs, SAMPLE_RATE)(signal)

            self.after(0, lambda: self.txt_output.insert("end", self.t("transcription_start")))

            for segment in result["segments"]:
                percent = min(0.99, segment['end'] / self.total_duration)
                self.after(0, lambda p=percent: self.prog_transcribe.set(p))
                self.after(0, lambda p=percent: self.lbl_progress.configure(
                    text=self.t("processing").format(int(p * 100))))

                start_f, end_f = int(segment["start"] * SAMPLE_RATE), int(segment["end"] * SAMPLE_RATE)
                seg_audio = signal[:, start_f:end_f]

                best_match, highest_sim = self.t("unknown"), 0
                if seg_audio.shape[1] > 1600:
                    with torch.no_grad():
                        emb = self.spk_model.encode_batch(seg_audio).squeeze(0)
                    for name, ref_emb in self.known_voices.items():
                        sim = torch.nn.functional.cosine_similarity(ref_emb, emb).item()
                        if sim > highest_sim:
                            highest_sim = sim
                            if sim > THRESHOLD: best_match = name

                line = f"[{best_match}]: {segment['text']}\n"
                self.after(0, lambda l=line: self.txt_output.insert("end", l))

            self.after(0, lambda: self.prog_transcribe.set(1.0))
            self.after(0, lambda: self.lbl_progress.configure(text=self.t("completed")))

        except Exception as e:
            msg = str(e)
            self.after(0, lambda: self.txt_output.insert("end",
                                                         self.t("critical_error").format(msg)))
        finally:
            if is_temp and os.path.exists(path): os.remove(path)


if __name__ == "__main__":
    app = ItsjustNotesApp()
    app.mainloop()