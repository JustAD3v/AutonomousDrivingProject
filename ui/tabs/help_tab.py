from PyQt6.QtWidgets import QWidget, QVBoxLayout, QTextBrowser

HELP_HTML = """
<h2>Autonomous Driving DRL </h2>
<p>Train and evaluate reinforcement-learning driving agents. The GUI builds a <code>src/main.py</code> command from your choices
and shows its output in the terminal panel.</p>

<h3>Getting started</h3>
<p>Open a tab, set it up and press its start button:</p>
<ul>
<li><b>Train:</b> choose the model type and, if needed, a config, then press
<b>Start training</b>. A file explorer opens in the project folder, where you
choose a name and location for the model.</li>
<li><b>Evaluate:</b> choose the model type and the model to load, then press
<b>Start evaluation</b>. The model must match the model type.</li>
</ul>
<p>Train and Evaluate have separate settings, so changing one does not change
the other. <b>Stop</b> ends the running process. Only one process can run at a
time.</p>

<h3>Train</h3>
<ul>
<li><b>Model Type:</b> the algorithm to train.</li>
<li><b>JSON Config:</b> optional training settings. Create one in the Config
tab, which fills this field in for you. Without one, the program defaults are
used.</li>
<li><b>Random Seed:</b> optional, overrides the seed in the config. A seed of 0
is currently ignored by the program.</li>
<li><b>Parallel:</b> collect samples in parallel. This checkbox currently
overrides the config.</li>
<li><b>Sweep:</b> experimental, for testing only. Saves one model file per run
in the sweep folder, which must already exist (default ./models).</li>
</ul>

<h3>Evaluate</h3>
<ul>
<li><b>Model Type:</b> the algorithm the model was trained with.</li>
<li><b>JSON Config:</b> use the config the model was trained with. It sets
the environment and action space. Without one, the default environment and
discrete actions are used.</li>
<li><b>Random Seed:</b> optional. Evaluation does not use the seed in the
config. A seed of 0 is currently ignored.</li>
<li><b>Render Live Visuals:</b> show the simulation in a window. Closing the
window stops the evaluation.</li>
<li><b>Render Delay:</b> pause between steps, in seconds.</li>
<li><b>Adversarial perturbation:</b> disturbs what the agent observes, to test
how robust it is. The environment itself is not changed.</li>
<li><b>Attack Type:</b> <i>fgsm</i> or <i>random</i>.</li>
<li><b>Attack Bound:</b> the maximum size of the perturbation.</li>
</ul>

<h3>Config</h3>
<p>Create your own training configuration:</p>
<ol>
<li>Choose the <b>Algorithm</b> to see its settings.</li>
<li>The program defaults are shown. Use <b>Load JSON</b> to start from a
file instead.</li>
<li>Edit the values and press <b>Save &amp; Apply JSON Config</b>.</li>
</ol>
<p>The saved path and the model type are filled in on the Train tab.</p>
<ul>
<li>Changing the algorithm, loading a file or pressing <b>Reset to
defaults</b> replaces unsaved edits.</li>
<li>When you load a file, check that the algorithm matches it.</li>
<li>All shown settings are saved. Other settings in the file are kept.</li>
<li>Leave <b>seed</b> empty for a random seed.</li>
<li>Check <i>Custom environment settings</i> to change the environment's
details.</li>
</ul>

<h3>Troubleshooting</h3>
<p>Read the terminal panel for error messages. An exit code of 0 means the
process finished normally. Check that the model file matches the selected model
type and action space.</p>
"""


class HelpTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        browser = QTextBrowser()
        browser.setHtml(HELP_HTML)
        layout.addWidget(browser)
