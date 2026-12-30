# 论文编译

正文位于 `body/graduate/content_original.tex`，中英文摘要位于 `page/graduate/abstract_original.tex`，参考文献正文位于 `body/graduate/post/references_original.tex`。模板许可见 [LICENSE](LICENSE)。

本地使用 Windows、MiKTeX、XeLaTeX、Biber 和系统字体仿宋、黑体、楷体、宋体、Times New Roman。进入本目录后，在 PowerShell 中执行以下命令。输出保存在独立目录。

```powershell
New-Item -ItemType Directory -Force build | Out-Null
xelatex -halt-on-error -output-directory=build thesis.tex
biber --input-directory build --output-directory build thesis
xelatex -halt-on-error -output-directory=build thesis.tex
xelatex -halt-on-error -output-directory=build thesis.tex
```

[阅读版 PDF](thesis.pdf) 对应入口 `thesis.tex`。编译结果位于 `build/thesis.pdf`。
