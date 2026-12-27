// Loaded before pi in the Windows sandbox. Bun's fs.realpath looks at every folder from C:\ down, and an AppContainer
// may not look at C:\ or C:\Users, so pi could not lock its files. This asks Windows for the path instead and, if that
// is refused too, takes the path as it is. It opens nothing the sandbox does not.
const fs = require("fs");
const path = require("path");
const { realpath, realpathSync } = fs;
const refused = (e) => e?.code === "EPERM" || e?.code === "EACCES";

const other = (p, options, error) => {
  try {
    return realpathSync.native(p, options);
  } catch (e) {
    if (!refused(e)) throw e;
  }
  if (typeof p !== "string") throw error;
  fs.statSync(p);
  return path.resolve(p);
};

fs.realpathSync = Object.assign((p, options) => {
  try {
    return realpathSync(p, options);
  } catch (e) {
    if (!refused(e)) throw e;
    return other(p, options, e);
  }
}, realpathSync);

fs.realpath = Object.assign((p, options, callback) => {
  if (typeof options === "function") [options, callback] = [undefined, options];
  realpath(p, options, (error, found) => {
    if (refused(error)) {
      try {
        [error, found] = [null, other(p, options, error)];
      } catch (e) {
        error = e;
      }
    }
    callback(error, found);
  });
}, realpath);
