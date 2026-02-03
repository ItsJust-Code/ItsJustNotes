# Contributing to It's Just Notes

First off, thank you for considering contributing to It's Just Notes! 🎉

It's people like you that make It's Just Notes such a great tool. We welcome contributions from everyone, whether you're fixing a typo, adding a new feature, or improving documentation.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [How Can I Contribute?](#how-can-i-contribute)
- [Development Setup](#development-setup)
- [Pull Request Process](#pull-request-process)
- [Coding Standards](#coding-standards)
- [Testing Guidelines](#testing-guidelines)
- [Adding Translations](#adding-translations)

---

## Code of Conduct

This project and everyone participating in it is governed by our commitment to fostering an open and welcoming environment. We pledge to make participation in our project a harassment-free experience for everyone, regardless of age, body size, disability, ethnicity, gender identity and expression, level of experience, nationality, personal appearance, race, religion, or sexual identity and orientation.

### Our Standards

**Positive behavior includes:**
- Being respectful and inclusive
- Gracefully accepting constructive criticism
- Focusing on what is best for the community
- Showing empathy towards other community members

**Unacceptable behavior includes:**
- Harassment, trolling, or discriminatory comments
- Public or private harassment
- Publishing others' private information without permission
- Other conduct which could reasonably be considered inappropriate

---

## How Can I Contribute?

### 🐛 Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When you create a bug report, include as many details as possible:

**Bug Report Template:**
```markdown
**Describe the bug**
A clear and concise description of what the bug is.

**To Reproduce**
Steps to reproduce the behavior:
1. Go to '...'
2. Click on '....'
3. Scroll down to '....'
4. See error

**Expected behavior**
What you expected to happen.

**Screenshots**
If applicable, add screenshots to help explain your problem.

**Environment:**
 - OS: [e.g. Windows 10, macOS 13.0, Ubuntu 22.04]
 - Python Version: [e.g. 3.9.7]
 - Application Version: [e.g. 1.0.0]

**Additional context**
Add any other context about the problem here.
```

### 💡 Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion, include:

- **Clear title and description** of the suggested enhancement
- **Specific examples** to demonstrate the use case
- **Explain why this enhancement would be useful** to most users
- **List any alternative solutions** you've considered

### 🔧 Your First Code Contribution

Unsure where to begin? Look for issues tagged with:
- `good first issue` - Good for newcomers
- `help wanted` - Issues that need assistance
- `documentation` - Documentation improvements

### 📝 Pull Requests

Follow these steps to submit a pull request:

1. **Fork the repository** and create your branch from `main`
2. **Make your changes** in your forked repository
3. **Test your changes** thoroughly
4. **Update documentation** if you've changed functionality
5. **Ensure code follows style guidelines**
6. **Submit a pull request** with a clear description

---

## Development Setup

### Prerequisites

- Python 3.8 or higher
- Git
- A code editor (VS Code, PyCharm, etc.)

### Setup Instructions

1. **Fork and clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/itsjust-notes.git
cd itsjust-notes
```

2. **Create a virtual environment**
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Create a feature branch**
```bash
git checkout -b feature/your-feature-name
```

5. **Make your changes and test**
```bash
python main.py
```

6. **Commit your changes**
```bash
git add .
git commit -m "Add: Brief description of your changes"
```

7. **Push to your fork**
```bash
git push origin feature/your-feature-name
```

8. **Open a Pull Request** on GitHub

---

## Pull Request Process

1. **Update the README.md** with details of changes if applicable
2. **Update the version numbers** in any examples files and the README.md to the new version that this Pull Request would represent
3. **Ensure all tests pass** and the application runs without errors
4. **Your PR will be reviewed** by maintainers who may request changes
5. **Once approved**, your PR will be merged by a maintainer

### PR Title Format

Use descriptive titles with prefixes:
- `Fix:` for bug fixes
- `Add:` for new features
- `Update:` for updates to existing features
- `Docs:` for documentation changes
- `Refactor:` for code refactoring
- `Test:` for adding or updating tests

**Examples:**
- `Fix: Microphone permission error on macOS`
- `Add: Export transcripts to PDF format`
- `Update: Improve speaker recognition accuracy`
- `Docs: Add installation guide for Linux`

---

## Coding Standards

### Python Style Guide

We follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) with some modifications:

**Key Points:**
- Use 4 spaces for indentation (no tabs)
- Maximum line length: 100 characters
- Use descriptive variable names
- Add docstrings to all functions and classes
- Keep functions focused and single-purpose

**Example:**
```python
def calculate_speaker_similarity(embedding1, embedding2):
    """
    Calculate cosine similarity between two speaker embeddings.
    
    Args:
        embedding1 (torch.Tensor): First speaker embedding
        embedding2 (torch.Tensor): Second speaker embedding
        
    Returns:
        float: Similarity score between 0 and 1
    """
    similarity = torch.nn.functional.cosine_similarity(
        embedding1, embedding2
    ).item()
    return similarity
```

### Code Organization

- **Keep files modular** - Separate concerns into different files/classes
- **Use meaningful names** - Functions and variables should be self-documenting
- **Comment complex logic** - Explain the "why", not just the "what"
- **Avoid magic numbers** - Use named constants instead

### Commit Messages

Write clear, concise commit messages:

```
Short (50 chars or less) summary

More detailed explanatory text, if necessary. Wrap it to about 72
characters or so. The blank line separating the summary from the body
is critical.

Further paragraphs come after blank lines.

- Bullet points are okay, too
- Use a hyphen or asterisk for bullets
```

---

## Testing Guidelines

### Manual Testing Checklist

Before submitting a PR, test the following:

- [ ] Application launches without errors
- [ ] Voice registration works (both mic and file upload)
- [ ] Audio segment selection works correctly
- [ ] Transcription produces accurate results
- [ ] Speaker identification labels speakers correctly
- [ ] Export/import voice profiles works
- [ ] Language switching works properly
- [ ] All buttons and UI elements respond correctly
- [ ] Application works on target platforms (Windows/macOS/Linux)

### Test Different Scenarios

- Test with different audio qualities
- Test with varying numbers of speakers (1-5+)
- Test with different audio lengths
- Test error handling (corrupted files, permissions, etc.)
- Test with different Whisper model sizes

---

## Adding Translations

We welcome translations to make the app accessible to more users!

### How to Add a New Language

1. **Open `main.py`** and find the `TRANSLATIONS` dictionary (around line 27)

2. **Add your language code** and translations:

```python
TRANSLATIONS = {
    "pt": { ... },
    "en": { ... },
    "es": {  # Spanish example
        "title": "It's Just Notes - Transcriptor con Identidad Vocal",
        "subtitle": "Transcripción Inteligente de Voz",
        # ... add all translation keys
    }
}
```

3. **Add a language toggle button** in the UI (around line 425)

4. **Test thoroughly** to ensure all UI elements display correctly

5. **Submit a PR** with your translation

### Translation Tips

- Keep translations concise to fit UI elements
- Test with longer text to ensure it doesn't break layouts
- Maintain the same tone and formality as the original
- Use native speaker review when possible

---

## Areas We Need Help With

### High Priority

- 🌍 **Translations**: Spanish, French, German, Chinese, Japanese, etc.
- 📱 **Platform Testing**: Test on different OS versions
- 🐛 **Bug Fixes**: Check issues labeled `bug`
- 📚 **Documentation**: Improve guides, add examples, create tutorials

### Medium Priority

- 🎨 **UI/UX Improvements**: Make the interface more intuitive
- ⚡ **Performance**: Optimize processing speed
- 🧪 **Testing**: Add automated tests
- 🔧 **Features**: Implement items from the roadmap

### Long Term

- 📱 **Mobile Version**: iOS/Android ports
- 🔌 **Plugins**: Extension system for custom features
- 🎓 **Tutorials**: Video guides and documentation

---

## Recognition

Contributors will be:
- Listed in the README.md
- Mentioned in release notes
- Given credit in the application (for significant contributions)

---

## Questions?

Don't hesitate to ask questions:
- **GitHub Discussions**: For general questions and ideas
- **GitHub Issues**: For specific bugs or features
- **Email**: contribute@itsjustnotes.com

---

## Thank You! 🙏

Your contributions make this project better for everyone. Whether it's a small typo fix or a major feature, every contribution is valued and appreciated!

Happy coding! 💙

---

**Last Updated**: February 2024
