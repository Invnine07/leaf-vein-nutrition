// ESLint 9 扁平配置：只做静态检查，不引入构建工具链
export default [
  {
    files: ['**/*.js'],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'commonjs',
      globals: {
        console: 'readonly',
        process: 'readonly',
        Buffer: 'readonly',
        require: 'readonly',
        module: 'writable',
        __dirname: 'readonly',
        setTimeout: 'readonly',
      },
    },
    rules: {
      'no-unused-vars': ['warn', { args: 'none' }],
      'no-undef': 'error',
      'no-var': 'error',
      eqeqeq: ['warn', 'smart'],
      'no-console': 'off',
    },
  },
  {
    ignores: ['node_modules/**', 'docs/**'],
  },
];
