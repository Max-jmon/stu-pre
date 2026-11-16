<template>
  <el-container style="height:100vh">
    <el-aside width="220px" class="aside">
      <div class="logo">学业预警系统</div>
      <el-menu :default-active="$route.path" router background-color="#1f2d3d"
               text-color="#cfd8e3" active-text-color="#ffd04b">
        <el-menu-item index="/dashboard"><el-icon><HomeFilled /></el-icon><span>工作台</span></el-menu-item>
        <el-menu-item v-if="isStaff()" index="/students"><el-icon><User /></el-icon><span>学生管理</span></el-menu-item>
        <el-menu-item v-if="isStaff()" index="/predict"><el-icon><Aim /></el-icon><span>风险预测</span></el-menu-item>
        <el-menu-item v-if="isStaff()" index="/alerts"><el-icon><Bell /></el-icon><span>预警名单</span></el-menu-item>
        <el-menu-item index="/analytics"><el-icon><DataAnalysis /></el-icon><span>实验看板</span></el-menu-item>
        <el-menu-item v-if="auth.user?.role === 'admin'" index="/users"><el-icon><UserFilled /></el-icon><span>用户管理</span></el-menu-item>
        <el-menu-item v-if="!isStaff()" index="/my"><el-icon><Warning /></el-icon><span>我的学业风险</span></el-menu-item>
      </el-menu>
    </el-aside>

    <el-container>
      <el-header class="header">
        <span class="title">{{ $route.meta.title || '' }}</span>
        <span class="spacer" />
        <el-tag :type="roleType" size="small">{{ roleText }}</el-tag>
        <span class="user">{{ auth.user?.name }}（{{ auth.user?.username }}）</span>
        <el-button link type="danger" @click="logout">退出</el-button>
      </el-header>
      <el-main><router-view /></el-main>
    </el-container>
  </el-container>
</template>

<script setup>
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import { auth, clearAuth, isStaff } from '../store'

const router = useRouter()
const roleText = computed(() => ({ admin: '管理员', teacher: '教师', student: '学生' }[auth.user?.role] || ''))
const roleType = computed(() => ({ admin: 'danger', teacher: 'primary', student: 'success' }[auth.user?.role] || 'info'))
function logout() { clearAuth(); router.push('/login') }
</script>

<style scoped>
.aside { background:#1f2d3d; }
.logo { color:#fff; font-weight:600; font-size:16px; text-align:center; padding:18px 0; letter-spacing:1px; }
.el-menu { border-right:none; }
.header { background:#fff; display:flex; align-items:center; box-shadow:0 1px 4px rgba(0,0,0,.06); }
.title { font-size:16px; font-weight:600; color:#1f4e79; }
.spacer { flex:1; }
.user { margin:0 12px; color:#555; font-size:13px; }
.el-main { background:#f5f7fa; }
</style>
