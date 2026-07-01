# Hexo 博客系统

基于 Hexo 静态博客生成器搭建的个人博客系统，使用 Butterfly 主题。

## 🛠️ 技术栈

- **框架**: [Hexo 7.3.0](https://hexo.io/)
- **主题**: [Butterfly 5.4.3](https://github.com/jerryc127/hexo-theme-butterfly)
- **部署**: GitHub Pages
- **语言**: Node.js
- **包管理**: npm

## 🚀 快速开始

### 环境要求

- Node.js (推荐 v14 或更高版本)
- Git

### 安装依赖

```bash
npm install
```

### 本地预览

```bash
npm run server
```

访问 `http://localhost:4000` 查看博客。

### 生成静态文件

```bash
npm run build
```

### 部署到 GitHub Pages

```bash
npm run deploy
```

## 📂 项目结构

```
.
├── _config.yml              # 站点配置文件
├── _config.butterfly.yml    # Butterfly 主题配置文件
├── package.json             # 依赖配置
├── scaffolds/               # 文章模板
├── source/                  # 资源文件夹
│   ├── _posts/             # 博客文章
│   └── img/                # 图片资源
├── themes/                  # 主题文件夹
└── public/                  # 生成的静态文件
```

## 🔧 主要功能

- ✅ Butterfly 主题美化
- ✅ 本地搜索功能
- ✅ 文章置顶功能
- ✅ 站点地图生成（Google & Baidu）
- ✅ 音乐播放器支持 (APlayer)
- ✅ 字数统计和阅读时长
- ✅ 代码高亮

## 📦 依赖插件

- `hexo-deployer-git` - Git 部署
- `hexo-generator-search` - 本地搜索
- `hexo-generator-sitemap` - 站点地图
- `hexo-generator-baidu-sitemap` - 百度站点地图
- `hexo-generator-index-pin-top` - 文章置顶
- `hexo-tag-aplayer` - 音乐播放器
- `hexo-wordcount` - 字数统计
- `hexo-theme-butterfly` - Butterfly 主题

## 📝 创建新文章

```bash
hexo new "文章标题"
```

## 🎨 自定义配置

### 站点配置

编辑 `_config.yml` 文件修改站点基本信息。

### 主题配置

编辑 `_config.butterfly.yml` 文件自定义主题样式和功能。

## ⚙️ 环境变量配置

需要在 `_config.yml` 中配置以下关键参数：

- `url`: 站点部署 URL
- `deploy.repo`: GitHub 仓库地址
- `deploy.branch`: 部署分支

## 📄 License

MIT License - 仅供个人学习使用

## 🔗 相关链接

- [Hexo 官方文档](https://hexo.io/docs/)
- [Butterfly 主题文档](https://butterfly.js.org/)
- [Hexo 插件列表](https://hexo.io/plugins/)

---

⚡ Built with [Hexo](https://hexo.io/) | 🦋 Theme [Butterfly](https://github.com/jerryc127/hexo-theme-butterfly)
