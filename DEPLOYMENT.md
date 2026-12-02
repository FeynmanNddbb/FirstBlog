# 发布流程

`main`是源码唯一分支，博客文章、配置和主题修改都提交到这里。

推送`main`后，GitHub Actions会自动安装依赖、构建Hexo站点，并把生成结果发布到GitHub Pages。日常发布只需推送源码，不要运行`hexo deploy`；站点文件由工作流发布，不再写入或覆盖源码分支。

本地预览构建使用：

```bash
npm run build
```
