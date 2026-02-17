// Minimal shim to satisfy @tensorflow/tfjs-react-native in Expo Go
module.exports = {
  DocumentDirectoryPath: '',
  ExternalDirectoryPath: '',
  TemporaryDirectoryPath: '',
  cachesDirectoryPath: '',
  readFile: async () => '',
  exists: async () => false,
  mkdir: async () => {},
  moveFile: async () => {},
  copyFile: async () => {},
  writeFile: async () => {},
  unlink: async () => {},
  stat: async () => ({}),
};
